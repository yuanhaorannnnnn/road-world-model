#include "PxPhysicsAPI.h"
#include "directdrivetrain/DirectDrivetrain.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace physx;
using namespace physx::vehicle2;

namespace {
constexpr float dt = 0.01f;
constexpr float wheelRadius = 0.343f;
constexpr float wheelHalfWidth = 0.158f;
const PxVec3 up(0, 0, 1);
const PxVec3 gravity(0, 0, -9.81f);
const PxVec3 chassisCenter(0, 0, 0.24f);
const PxVec3 chassisHalfExtents(2.25f, 0.86f, 0.46f);
thread_local std::string error;

struct Pose {
    float p[3];
    float q[4];
};
struct WheelState {
    Pose pose;
    float hitPosition[3];
    float normal[3];
    float jounce, separation, rotationSpeed, rotationAngle, steer, friction, load, planeOffset;
    float suspensionForce[3];
    float tireForce[3];
    int32_t hit, contact, hitPositionValid;
};
struct Snapshot {
    Pose chassis;
    float velocity[3], angularVelocity[3];
    float throttle, brake, steer;
    WheelState wheels[4];
    uint32_t tick;
};
struct Contact {
    float p[3], normal[3], impulse[3], separation;
    int32_t obstacle;
};
struct Box {
    float p[3], half[3];
};
struct Obstacle {
    PxRigidDynamic* actor;
    PxTransform initialPose;
};

void store(float (&target)[3], const PxVec3& v) {
    target[0] = v.x;
    target[1] = v.y;
    target[2] = v.z;
}
void store(Pose& target, const PxTransform& t) {
    store(target.p, t.p);
    target.q[0] = t.q.x;
    target.q[1] = t.q.y;
    target.q[2] = t.q.z;
    target.q[3] = t.q.w;
}
PxTransform pose(const float* p, float yaw) {
    return {PxVec3(p[0], p[1], p[2]), PxQuat(yaw, up)};
}

struct Sdk {
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    PxPhysics* physics = nullptr;
    bool extension = false;

    Sdk() {
        if (foundation) {
            physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
            if (physics) extension = PxInitVehicleExtension(*foundation);
        }
    }
    ~Sdk() {
        if (extension) PxCloseVehicleExtension();
        PX_RELEASE(physics);
        PX_RELEASE(foundation);
    }
};
Sdk& sdk() {
    static Sdk instance;
    if (!instance.extension) throw std::runtime_error("Unable to initialize PhysX 5 Vehicle2");
    return instance;
}

struct Drive : snippetvehicle::DirectDriveVehicle {
    PxVehiclePhysXRoadGeometryQueryState query[4]{};

    void getDataForPhysXRoadGeometrySceneQueryComponent(
        const PxVehicleAxleDescription*& axles,
        const PxVehiclePhysXRoadGeometryQueryParams*& params,
        PxVehicleArrayData<const PxReal>& steering,
        const PxVehicleRigidBodyState*& body,
        PxVehicleArrayData<const PxVehicleWheelParams>& wheels,
        PxVehicleArrayData<const PxVehicleSuspensionParams>& suspensions,
        PxVehicleArrayData<const PxVehiclePhysXMaterialFrictionParams>& friction,
        PxVehicleArrayData<PxVehicleRoadGeometryState>& roads,
        PxVehicleArrayData<PxVehiclePhysXRoadGeometryQueryState>& hits) override {
        PhysXActorVehicle::getDataForPhysXRoadGeometrySceneQueryComponent(
            axles, params, steering, body, wheels, suspensions, friction, roads, hits);
        hits.setData(query);
    }
};

PxFilterFlags filter(PxFilterObjectAttributes, PxFilterData,
                     PxFilterObjectAttributes, PxFilterData,
                     PxPairFlags& flags, const void*, PxU32) {
    flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eDETECT_CCD_CONTACT |
            PxPairFlag::eNOTIFY_TOUCH_FOUND | PxPairFlag::eNOTIFY_TOUCH_PERSISTS |
            PxPairFlag::eNOTIFY_TOUCH_CCD | PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return PxFilterFlag::eDEFAULT;
}

class Simulation final : public PxSimulationEventCallback {
public:
    std::vector<Obstacle> obstacles;
    std::vector<Box> egoParts;  // reset recreates Vehicle2, so own the descriptors.
    void attach(PxRigidActor& actor, const Box& part) {
        const PxVec3 center(part.p[0], part.p[1], part.p[2]);
        const PxBoxGeometry geometry(part.half[0], part.half[1], part.half[2]);
        if (!center.isFinite() || !geometry.isValid())
            throw std::runtime_error("Invalid compound box");
        auto* shape = PxRigidActorExt::createExclusiveShape(
            actor, geometry, *material, PxShapeFlag::eSIMULATION_SHAPE);
        if (!shape) throw std::runtime_error("Unable to attach compound box");
        shape->setLocalPose(PxTransform(center));
    }

    std::vector<Contact> contacts;
    std::unique_ptr<Drive> vehicle;
    PxVehiclePhysXSimulationContext context;
    PxScene* scene = nullptr;
    PxDefaultCpuDispatcher* dispatcher = nullptr;
    PxMaterial* material = nullptr;
    PxRigidStatic* road = nullptr;
    PxConvexMesh* wheelCylinder = nullptr;
    bool sweep = true;
    uint32_t tick = 0;

    ~Simulation() {
        destroyVehicle();
        for (const auto& obstacle : obstacles) obstacle.actor->release();
        PX_RELEASE(road);
        if (wheelCylinder) PxVehicleUnitCylinderSweepMeshDestroy(wheelCylinder);
        PX_RELEASE(scene);
        PX_RELEASE(dispatcher);
        PX_RELEASE(material);
    }

    void initialize(const float* vertices, PxU32 vertexCount,
                    const uint32_t* triangles, PxU32 triangleCount,
                    const Box* specs, PxU32 boxCount, bool useSweep, const float* initialYaw,
                    const Box* parts = nullptr, const uint32_t* counts = nullptr) {
        if (parts) {
            egoParts.assign(parts, parts + counts[0]);
            parts += counts[0];
        }
        auto& physics = *sdk().physics;
        sweep = useSweep;
        obstacles.reserve(boxCount);
        material = physics.createMaterial(0.70f, 0.65f, 0.05f);
        dispatcher = PxDefaultCpuDispatcherCreate(0);
        if (!material || !dispatcher) throw std::runtime_error("PhysX material or dispatcher allocation failed");
        PxSceneDesc desc(physics.getTolerancesScale());
        desc.gravity = gravity;
        desc.cpuDispatcher = dispatcher;
        desc.filterShader = filter;
        desc.simulationEventCallback = this;
        desc.flags |= PxSceneFlag::eENABLE_ENHANCED_DETERMINISM | PxSceneFlag::eENABLE_CCD;
        scene = physics.createScene(desc);
        if (!scene) throw std::runtime_error("Unable to create PhysX scene");

        PxCookingParams cooking(physics.getTolerancesScale());
        PxTriangleMeshDesc meshDesc;
        meshDesc.points.stride = sizeof(float) * 3;
        meshDesc.points.count = vertexCount;
        meshDesc.points.data = vertices;
        meshDesc.triangles.stride = sizeof(uint32_t) * 3;
        meshDesc.triangles.count = triangleCount;
        meshDesc.triangles.data = triangles;
        auto* mesh = PxCreateTriangleMesh(cooking, meshDesc, physics.getPhysicsInsertionCallback());
        if (!mesh) throw std::runtime_error("Unable to cook the supplied road triangle mesh");
        road = PxCreateStatic(physics, PxTransform(PxIdentity), PxTriangleMeshGeometry(mesh), *material);
        mesh->release();
        if (!road) throw std::runtime_error("Unable to create the road actor");
        scene->addActor(*road);

        context.setToDefault();
        context.frame.lngAxis = PxVehicleAxes::ePosX;
        context.frame.latAxis = PxVehicleAxes::ePosY;
        context.frame.vrtAxis = PxVehicleAxes::ePosZ;
        context.scale.scale = 1.0f;
        context.gravity = gravity;
        context.physxScene = scene;
        context.physxActorUpdateMode = PxVehiclePhysXActorUpdateMode::eAPPLY_ACCELERATION;
        if (sweep) {
            wheelCylinder = PxVehicleUnitCylinderSweepMeshCreate(context.frame, physics, cooking);
            if (!wheelCylinder) throw std::runtime_error("Unable to cook the Vehicle2 wheel sweep cylinder");
            context.physxUnitCylinderSweepMesh = wheelCylinder;
        }
        for (PxU32 i = 0; i < boxCount; ++i) {
            const Box& box = specs[i];
            const PxBoxGeometry geometry(box.half[0], box.half[1], box.half[2]);
            const auto initialPose = pose(box.p, initialYaw ? initialYaw[i] : 0.0f);
            auto* actor = parts ? physics.createRigidDynamic(initialPose)
                                : PxCreateKinematic(physics, initialPose, geometry, *material, 1.0f);
            if (!actor) throw std::runtime_error("Unable to create kinematic obstacle");
            obstacles.push_back({actor, initialPose});
            if (parts) {
                actor->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
                for (PxU32 j = 0; j < counts[i + 1]; ++j) attach(*actor, *parts++);
            }
            scene->addActor(*actor);
        }
    }

    void reset(const float* spawn, float yaw) {
        destroyVehicle();
        for (const auto& obstacle : obstacles) {
            obstacle.actor->setGlobalPose(obstacle.initialPose);
            obstacle.actor->setKinematicTarget(obstacle.initialPose);
        }
        contacts.clear();
        tick = 0;
        vehicle = std::make_unique<Drive>();
        configureVehicle(*vehicle);
        auto& physics = *sdk().physics;
        const PxCookingParams cooking(physics.getTolerancesScale());
        if (!vehicle->initialize(physics, cooking, *material)) {
            destroyVehicle();
            throw std::runtime_error("Invalid Vehicle2 reference vehicle configuration");
        }
        vehicle->mTransmissionCommandState.gear = PxVehicleDirectDriveTransmissionCommandState::eFORWARD;
        auto& actor = *vehicle->mPhysXState.physxActor.rigidBody;
        if (egoParts.empty()) {
            PxShape* chassis = PxRigidActorExt::createExclusiveShape(
                actor, PxBoxGeometry(chassisHalfExtents), *material, PxShapeFlag::eSIMULATION_SHAPE);
            if (!chassis) throw std::runtime_error("Unable to create chassis collision shape");
            chassis->setLocalPose(PxTransform(chassisCenter));
        } else {
            for (const auto& part : egoParts) attach(actor, part);
        }
        actor.setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, true);
        vehicle->setUpActor(*scene, pose(spawn, yaw), "reference_vehicle");

        // Populate the t=0 diagnostic without applying forces or advancing the scene.
        PxVehicleReadRigidBodyStateFromPhysXActor(actor, vehicle->mBaseState.rigidBodyState);
        vehicle->PxVehiclePhysXRoadGeometrySceneQueryComponent::update(dt, context);
        vehicle->PxVehicleSuspensionComponent::update(dt, context);
        vehicle->PxVehicleTireComponent::update(dt, context);
        vehicle->PxVehicleWheelComponent::update(dt, context);
    }

    void setState(const float* pos, const float* quat, const float* linVel,
                  const float* angVel, const float* wheelOmega, float steer, uint32_t startTick) {
        if (!vehicle) throw std::runtime_error("Vehicle not initialized");
        auto& actor = *vehicle->mPhysXState.physxActor.rigidBody;
        PxQuat q(quat[0], quat[1], quat[2], quat[3]);
        if (!q.isFinite() || q.magnitudeSquared() < 1e-8f) q = PxQuat(PxIdentity);
        else q.normalize();
        actor.setGlobalPose(PxTransform(PxVec3(pos[0], pos[1], pos[2]), q));
        auto* dyn = actor.is<PxRigidDynamic>();
        if (dyn) {
            dyn->setLinearVelocity(PxVec3(linVel[0], linVel[1], linVel[2]));
            dyn->setAngularVelocity(PxVec3(angVel[0], angVel[1], angVel[2]));
            dyn->wakeUp();
        }
        for (int i = 0; i < 4; ++i) {
            const float omega = wheelOmega ? wheelOmega[i] : 0.0f;
            vehicle->mBaseState.wheelRigidBody1dStates[i].rotationSpeed = omega;
            vehicle->mBaseState.wheelRigidBody1dStates[i].correctedRotationSpeed = omega;
        }
        vehicle->mCommandState.steer = steer;
        contacts.clear();
        tick = startTick;
        PxVehicleReadRigidBodyStateFromPhysXActor(actor, vehicle->mBaseState.rigidBodyState);
        vehicle->PxVehiclePhysXRoadGeometrySceneQueryComponent::update(dt, context);
        vehicle->PxVehicleSuspensionComponent::update(dt, context);
        vehicle->PxVehicleTireComponent::update(dt, context);
        vehicle->PxVehicleWheelComponent::update(dt, context);
    }

    void step(float throttle, float brake, float steer, bool reverse = false) {
        using Transmission = PxVehicleDirectDriveTransmissionCommandState;
        const auto wanted = reverse ? Transmission::eREVERSE : Transmission::eFORWARD;
        auto& gear = vehicle->mTransmissionCommandState.gear;
        if (gear != wanted) {
            const PxVec3 velocity = vehicle->mPhysXState.physxActor.rigidBody->getLinearVelocity();
            const PxVec3 horizontal = velocity - velocity.dot(up) * up;
            if (horizontal.magnitudeSquared() > 0.25f * 0.25f) {
                throttle = 0;
                brake = 1;
            } else {
                gear = wanted;
            }
        }
        auto& command = vehicle->mCommandState;
        command.throttle = throttle;
        command.nbBrakes = 1;
        command.brakes[0] = brake;
        command.steer = steer;
        contacts.clear();
        vehicle->step(dt, context);
        scene->simulate(dt);
        PxU32 deviceError = 0;
        if (!scene->fetchResults(true, &deviceError) || deviceError || !vehicle->mPhysXState.physxActor.rigidBody->getGlobalPose().isFinite())
            throw std::runtime_error("PhysX rigid-body step failed");
        ++tick;
    }

    void read(Snapshot& result) const {
        const auto& actor = *vehicle->mPhysXState.physxActor.rigidBody;
        const PxTransform chassis = actor.getGlobalPose();
        const auto& states = vehicle->mBaseState;
        store(result.chassis, chassis);
        store(result.velocity, actor.getLinearVelocity());
        store(result.angularVelocity, actor.getAngularVelocity());
        result.throttle = vehicle->mCommandState.throttle;
        result.brake = vehicle->mCommandState.brakes[0];
        result.steer = vehicle->mCommandState.steer;
        result.tick = tick;
        for (size_t index = 0; index < 4; ++index) {
            auto& wheel = result.wheels[index];
            const auto& geometry = states.roadGeomStates[index];
            const auto& suspension = states.suspensionStates[index];
            const auto& rotation = states.wheelRigidBody1dStates[index];
            const auto wheelPose = chassis * states.wheelLocalPoses[index].localPose;
            store(wheel.pose, wheelPose);
            wheel.hit = geometry.hitState;
            wheel.contact = wheel.hit && suspension.separation <= 0.0f;
            const PxVec3 point = vehicle->query[index].hitPosition;
            // The SDK's overlap retry can return the new plane with the original sweep's point.
            wheel.hitPositionValid = wheel.hit && point.isFinite() &&
                std::abs(geometry.plane.distance(point)) < 0.005f &&
                (point - wheelPose.p).magnitudeSquared() < 0.81f;
            store(wheel.hitPosition, point);
            store(wheel.normal, geometry.plane.n);
            wheel.planeOffset = geometry.plane.d;
            wheel.jounce = suspension.jounce;
            wheel.separation = suspension.separation;
            wheel.rotationSpeed = rotation.rotationSpeed;
            wheel.rotationAngle = rotation.rotationAngle;
            wheel.steer = states.steerCommandResponseStates[index];
            wheel.friction = states.tireGripStates[index].friction;
            wheel.load = states.tireGripStates[index].load;
            store(wheel.suspensionForce, states.suspensionForces[index].force);
            const auto& forces = states.tireForces[index].forces;
            store(wheel.tireForce, forces[0] + forces[1]);
        }
    }

private:
    void destroyVehicle() {
        if (vehicle && vehicle->mPhysXState.physxActor.rigidBody) vehicle->destroy();
        vehicle.reset();
    }

    void configureVehicle(Drive& car) const {
        auto& base = car.mBaseParams;
        base.frame = context.frame;
        base.scale = context.scale;
        base.axleDescription.setToDefault();
        const PxU32 front[] = {0, 1}, rear[] = {2, 3};
        base.axleDescription.addAxle(2, front);
        base.axleDescription.addAxle(2, rear);
        base.rigidBodyParams.mass = 2010.0f;
        base.rigidBodyParams.moi = PxVec3(750, 3200, 3414);
        base.brakeResponseParams[0].maxResponse = 1875.0f;
        base.steerResponseParams.maxResponse = PxPi / 6.0f;
        car.mDirectDriveParams.directDriveThrottleResponseParams.maxResponse = 750.0f;
        base.ackermannParams[0] = {{1, 0}, 2.86f, 1.59f, 1.0f};
        base.suspensionStateCalculationParams = {PxVehicleSuspensionJounceCalculationType::eSWEEP, false};
        for (int i = 0; i < 4; ++i) {
            const bool isFront = i < 2;
            const float y = i % 2 ? -0.795f : 0.795f;
            const float x = isFront ? 1.27f : -1.59f;
            const float sprungMass = isFront ? 559.0f : 446.0f;
            base.brakeResponseParams[0].wheelResponseMultipliers[i] = 1.0f;
            base.steerResponseParams.wheelResponseMultipliers[i] = isFront ? 1.0f : 0.0f;
            car.mDirectDriveParams.directDriveThrottleResponseParams.wheelResponseMultipliers[i] = 1.0f;
            base.suspensionParams[i] = {PxTransform(PxVec3(x, y, -0.108f)), -up, 0.221f, PxTransform(PxIdentity)};
            base.suspensionComplianceParams[i].suspForceAppPoint.addPair(0.0f, PxVec3(-0.112f, 0, 0));
            base.suspensionComplianceParams[i].tireForceAppPoint.addPair(0.0f, PxVec3(-0.112f, 0, 0));
            base.suspensionForceParams[i] = {isFront ? 33300.0f : 26500.0f, isFront ? 8600.0f : 6850.0f, sprungMass};
            base.wheelParams[i] = {wheelRadius, wheelHalfWidth, 20.0f, 1.17f, 0.25f};
            base.tireForceParams[i] = {
                0.01f, isFront ? 118700.0f : 143900.0f, 24525.0f, 0.0f,
                {{0.0f, 1.0f}, {0.1f, 1.0f}, {1.0f, 1.0f}}, (sprungMass + 20.0f) * 9.81f,
                {{0.0f, 0.23f}, {3.0f, 3.0f}}
            };
        }
        car.mPhysXParams.create(base.axleDescription, PxQueryFilterData(PxQueryFlag::eSTATIC), nullptr,
            nullptr, 0, 0.90f, PxTransform(PxIdentity), chassisHalfExtents, PxTransform(chassisCenter));
        if (sweep) car.mPhysXParams.physxRoadGeometryQueryParams.roadGeometryQueryType = PxVehiclePhysXRoadGeometryQueryType::eSWEEP;
    }

    void onContact(const PxContactPairHeader& header, const PxContactPair* pairs, PxU32 count) override {
        const auto* ego = vehicle->mPhysXState.physxActor.rigidBody;
        if (header.actors[0] != ego && header.actors[1] != ego) return;
        const bool egoFirst = header.actors[0] == ego;
        const auto* other = header.actors[egoFirst ? 1 : 0];
        const auto obstacle = std::find_if(obstacles.begin(), obstacles.end(),
            [other](const Obstacle& candidate) { return candidate.actor == other; });
        const int32_t obstacleIndex = obstacle == obstacles.end() ? -1 : int32_t(obstacle - obstacles.begin());
        const float sign = egoFirst ? 1.0f : -1.0f;
        for (PxU32 i = 0; i < count; ++i) {
            // PhysX reports each manifold's stored points, including speculative positive separations.
            PxContactPairPoint points[64];
            const PxU32 pointCount = pairs[i].extractContacts(points, 64);
            for (PxU32 j = 0; j < pointCount; ++j) {
                const auto& point = points[j];
                Contact event;
                store(event.p, point.position);
                store(event.normal, sign * point.normal);
                store(event.impulse, sign * point.impulse);
                event.separation = point.separation;
                event.obstacle = obstacleIndex;
                contacts.push_back(event);
            }
        }
    }
    void onConstraintBreak(PxConstraintInfo*, PxU32) override {}
    void onWake(PxActor**, PxU32) override {}
    void onSleep(PxActor**, PxU32) override {}
    void onTrigger(PxTriggerPair*, PxU32) override {}
    void onAdvance(const PxRigidBody* const*, const PxTransform*, PxU32) override {}
};

template<class Action, class Result>
Result reportError(Action action, Result failure) {
    try {
        return action();
    } catch (const std::exception& exception) {
        error = exception.what();
        return failure;
    }
}

}  // namespace

#define RW_API extern "C" __attribute__((visibility("default")))

RW_API uint32_t rw_snapshot_size() { return sizeof(Snapshot); }
RW_API const char* rw_error() { return error.c_str(); }
RW_API Simulation* rw_create_oriented(const float* v, uint32_t nv, const uint32_t* t, uint32_t nt,
                                      const float* spawn, float yaw, const Box* boxes, uint32_t nb,
                                      int sweep, const float* obstacleYaw) {
    return reportError([&] {
        auto world = std::make_unique<Simulation>();
        world->initialize(v, nv, t, nt, boxes, nb, sweep != 0, obstacleYaw);
        world->reset(spawn, yaw);
        return world.release();
    }, static_cast<Simulation*>(nullptr));
}
RW_API Simulation* rw_create_compound(const float* v, uint32_t nv, const uint32_t* t, uint32_t nt,
                                      const float* spawn, float yaw, const Box* boxes, uint32_t nb,
                                      int sweep, const float* obstacleYaw,
                                      const Box* parts, const uint32_t* counts, uint32_t total) {
    return reportError([&] {
        // Flattened actor-local boxes, ego first, then obstacles in pose order.
        if (!parts || !counts || (nb && !boxes)) throw std::runtime_error("Missing compound data");
        uint64_t sum = 0;
        for (uint64_t i = 0; i <= nb; ++i) {
            if (!counts[i] || counts[i] > 64) throw std::runtime_error("Invalid compound count");
            sum += counts[i];
        }
        if (sum != total) throw std::runtime_error("Compound size mismatch");
        auto world = std::make_unique<Simulation>();
        world->initialize(v, nv, t, nt, boxes, nb, sweep != 0, obstacleYaw, parts, counts);
        world->reset(spawn, yaw);
        return world.release();
    }, static_cast<Simulation*>(nullptr));
}
RW_API Simulation* rw_create(const float* v, uint32_t nv, const uint32_t* t, uint32_t nt,
                             const float* spawn, float yaw, const Box* boxes, uint32_t nb, int sweep) {
    return rw_create_oriented(v, nv, t, nt, spawn, yaw, boxes, nb, sweep, nullptr);
}
RW_API void rw_destroy(Simulation* world) { delete world; }
RW_API int rw_reset(Simulation* world, const float* spawn, float yaw) {
    return reportError([&] {
        world->reset(spawn, yaw);
        return 1;
    }, 0);
}
RW_API int rw_set_state(Simulation* world, const float* pos, const float* quat,
                        const float* linVel, const float* angVel,
                        const float* wheelOmega, float steer, uint32_t startTick) {
    return reportError([&] {
        world->setState(pos, quat, linVel, angVel, wheelOmega, steer, startTick);
        return 1;
    }, 0);
}
RW_API int rw_step(Simulation* world, float throttle, float brake, float steer) {
    return reportError([&] {
        world->step(throttle, brake, steer);
        return 1;
    }, 0);
}
RW_API int rw_step_gear(Simulation* world, float throttle, float brake, float steer, int reverse) {
    return reportError([&] {
        world->step(throttle, brake, steer, reverse != 0);
        return 1;
    }, 0);
}
RW_API int rw_is_reverse(const Simulation* world) {
    return world->vehicle->mTransmissionCommandState.gear == PxVehicleDirectDriveTransmissionCommandState::eREVERSE;
}
RW_API void rw_read(const Simulation* world, Snapshot* result) { world->read(*result); }
RW_API uint32_t rw_contact_count(const Simulation* world) { return static_cast<uint32_t>(world->contacts.size()); }
RW_API void rw_contact(const Simulation* world, uint32_t index, Contact* result) { *result = world->contacts[index]; }
RW_API void rw_obstacle_pose(const Simulation* world, uint32_t index, Pose* result) {
    store(*result, world->obstacles[index].actor->getGlobalPose());
}
RW_API void rw_obstacle_target(Simulation* world, uint32_t index, const float* p, float yaw) {
    world->obstacles[index].actor->setKinematicTarget(pose(p, yaw));
}

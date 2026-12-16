// Internal, process-local binding. Accessed only inside driver.transaction().
#include "context.h"
#include "skin.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstring>
#include <unordered_map>

namespace py = pybind11;
namespace rw {

template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
const T *checked_array(const Array<T> &value, std::initializer_list<py::ssize_t> dims) {
    require(size_t(value.ndim()) == dims.size() && std::equal(dims.begin(), dims.end(), value.shape()),
            "Unexpected GPU buffer shape");
    return value.data();
}

template <class T> py::array_t<T> read(const void *data, int h, int w, int channels = 1) {
    py::array_t<T> result = channels == 1 ? py::array_t<T>({h, w}) : py::array_t<T>({h, w, channels});
    RW(cudaMemcpy(result.mutable_data(), data, result.nbytes(), cudaMemcpyDeviceToHost));
    return result;
}

namespace {
std::unique_ptr<Cloud> cloud(const Array<double> &xyz, const Array<double> &normals,
                             const Array<double> &radii, const Array<uint8_t> &colors) {
    auto n = xyz.shape(0);
    require(n <= 32000000, "Point count outside supported range");
    auto v = std::make_unique<Cloud>();
    auto *p = checked_array(xyz, {n, 3}), *a = checked_array(normals, {n, 3}),
         *r = checked_array(radii, {n});
    auto *rgb = reinterpret_cast<const uchar3 *>(checked_array(colors, {n, 3}));
    py::gil_scoped_release release;
    v->load(p, a, r, rgb, int(n));
    return v;
}
std::unique_ptr<Donor> donor(const Array<uint8_t> &pixels, const Array<uint8_t> &layers,
                             const Array<float> &depth, const Array<uint8_t> &parallax) {
    require(layers.ndim() == 2 && layers.shape(0) <= 4096 && layers.shape(1) <= 4096,
            "Unexpected donor shape");
    int h = layers.shape(0), w = layers.shape(1);
    auto *rgb = reinterpret_cast<const uchar3 *>(checked_array(pixels, {h, w, 3}));
    auto *z = checked_array(depth, {h, w});
    auto *extra =
        parallax.size() ? reinterpret_cast<const uchar4 *>(checked_array(parallax, {h, w, 4})) : nullptr;
    auto *base = layers.data();
    py::gil_scoped_release release;
    return std::make_unique<Donor>(rgb, base, z, extra, w, h);
}
} // namespace

class Device {
    Context gl;
    Frame frame;
    SkinRenderer renderer;
    std::unique_ptr<Raster> raster;
    std::unordered_map<int, std::unique_ptr<Mesh>> assets;
    std::unordered_map<int, std::unique_ptr<Texture>> textures;
    int next = 1;
    GLuint tex(int key) const {
        if (!key) return 0;
        auto i = textures.find(key);
        require(i != textures.end(), "Texture not resident");
        return i->second->id;
    }
    bool started = false, background = false, composed = false;

    void drawing(bool has_background = false) const {
        require(gl.active && started && (!has_background || background), "No active GPU exposure");
    }
    Mesh &mesh(int key) const {
        auto i = assets.find(key);
        require(i != assets.end(), "Mesh not resident");
        return *i->second;
    }

  public:
    explicit Device(const std::string &path) : gl(path) {
        gl.bind();
        try {
            raster = std::make_unique<Raster>(gl);
        } catch (...) {
            gl.release();
            throw;
        }
        gl.release();
    }
    ~Device() {
        try {
            if (!gl.active) gl.bind();
            assets.clear();
            textures.clear();
            raster.reset();
            gl.release();
        } catch (...) {
            // The driver may have been torn down by the Python interpreter.
        }
    }
    void bind() { gl.bind(); }
    void release() {
        started = background = composed = false;
        gl.release();
    }
    py::dict info() const {
        py::dict d;
        d["gpu"] = gl.gpu;
        d["gpu_index"] = gl.device;
        d["capability"] = gl.major * 10 + gl.minor;
        d["renderer"] = gl.renderer;
        d["opengl"] = gl.version;
        d["mesh_color_samples"] = gl.samples ? 4 : 1;
        d["cuda_driver"] = gl.driver;
        d["cuda_toolkit"] = CUDART_VERSION;
        return d;
    }
    void begin(int w, int h, const Array<double> &k, const Array<double> &pose,
               const Array<double> &view) {
        require(gl.active, "GPU context not bound");
        const double *K = checked_array(k, {3, 3});
        Lens l{};
        l.w = w;
        l.h = h;
        l.fx = K[0];
        l.fy = K[4];
        l.cx = K[2];
        l.cy = K[5];
        require(l.fx > 0 && l.fy > 0 && K[1] == 0 && K[3] == 0, "Expected a rectilinear pinhole");
        std::copy_n(checked_array(pose, {4, 4}), 16, l.pose);
        std::copy_n(checked_array(view, {4, 4}), 16, l.view);
        frame.start(l);
        started = true;
        background = composed = false;
    }
    int upload(const Array<float> &vertices, const Array<int> &indices) {
        require(gl.active, "GPU context not bound");
        require(vertices.ndim() == 2 && vertices.shape(0) <= 30000000 && indices.size() <= 90000000,
                "Invalid geometry extent");
        int key = next++;
        assets.emplace(key, std::make_unique<Mesh>(vertices.data(), vertices.shape(0), vertices.shape(1),
                                                   indices.data(), indices.size()));
        return key;
    }
    void drop(int key) {
        require(gl.active, "GPU context not bound");
        assets.erase(key);
        textures.erase(key);
    }
    int texture(const Array<uint8_t> &rgba, bool tiled) {
        require(gl.active && rgba.ndim() == 3 && rgba.shape(2) == 4 && rgba.shape(0) <= 4096 &&
                    rgba.shape(1) <= 4096,
                "Invalid shader texture");
        int key = next++, width = rgba.shape(1), height = rgba.shape(0);
        auto pixels = rgba.data();
        py::gil_scoped_release release;
        textures.emplace(key, std::make_unique<Texture>(width, height, pixels, tiled));
        return key;
    }
    void environment(const Array<float> &setup, const Array<int> &bindings, const Array<int> &materials,
                     const Array<float> &poses, bool shadows, int layer,
                     const py::object &fades) {
        drawing();
        bool cascades = setup.size() == 16;
        auto *v = checked_array(setup, {cascades ? 16 : 8});
        auto *keys = checked_array(bindings, {4});
        require(v[2] > 0 && v[5] > 0, "Unsupported sun direction or shadow range");
        Environment e{{v[0], v[1], v[2]}, {v[3], v[4]}, v[5],          v[6],         v[7],
                      tex(keys[0]),       tex(keys[1]), bool(keys[2]), bool(keys[3])};
        require(layer == 0 || (cascades && shadows && layer == 1), "Invalid shadow layer");
        if (cascades) {
            require(e.district && v[10] > 0 && v[11] < v[12] && v[12] < v[15] &&
                        v[15] < v[13] && v[13] < v[14],
                    "Invalid district charts or fade ranges");
            e.far_chart = {v[8], v[9], 1.f / v[10]};
            std::copy_n(v + 11, 4, e.bands.data());
            e.model_cull = v[15];
            e.layer = layer;
        }
        require(e.district || shadows || background, "Scenery needs its original surfel depth");
        int n = materials.shape(0);
        auto *items = checked_array(materials, {n, 5});
        auto *matrix = checked_array(poses, {n, 4, 4});
        Array<float> lod;
        const float *weights = nullptr;
        if (!fades.is_none()) {
            require(cascades && !shadows, "Unexpected LOD parameters");
            lod = fades.cast<Array<float>>();
            weights = checked_array(lod, {n, 2});
        }
        std::vector<Draw> inputs(n);
        bool capture = false;
        for (auto &item : inputs) {
            item.mesh = &mesh(items[0]);
            item.diffuse = tex(items[1]);
            item.normal = tex(items[2]);
            item.rough = tex(items[3]);
            item.detail = tex(items[4]);
            if (weights) {
                item.fade = *weights++;
                item.role = *weights++;
                require(std::abs(item.fade) <= 1 && item.role >= 0 && item.role <= 3 &&
                            std::floor(item.role) == item.role && (!capture || item.role == 2),
                        "Invalid LOD weight, layer or order");
                capture = item.role == 2;
            }
            std::copy_n(matrix, 16, item.transform.data());
            items += 5;
            matrix += 16;
        }
        py::gil_scoped_release release;
        if (shadows)
            raster->shadows(e, inputs);
        else {
            raster->colour(frame, e, inputs);
            background = true;
        }
    }
    void points(const Cloud &cloud, bool context) {
        drawing(context);
        cloud.project(frame, context);
        background = true;
    }
    void contact(const Contact &surface) {
        drawing(true);
        surface.project(frame);
    }
    void reproject(int width, int height, int base, const std::vector<const Donor *> &donors,
                   const Array<double> &table, const Array<double> &inv, bool parallax) {
        drawing(true);
        int count = static_cast<int>(donors.size());
        require(base >= 0 && base <= count && count <= 8,
                "Only four primary and four alternate donors are supported");
        if (!count) return;
        Selection data{};
        data.w = width;
        data.h = height;
        data.count = count;
        data.base = base;
        std::copy_n(checked_array(inv, {64}), 64, data.inverse_z);
        auto *m = checked_array(table, {count, 26});
        double peak = 0.;
        for (int i = 0; i < count; ++i, m += 26) {
            require(donors[i] != nullptr, "Missing optical view");
            auto &v = data.views[i];
            v = donors[i]->select(width, height);
            require(!parallax || v.planes, "Missing transport data");
            std::copy_n(m, 12, v.forward);
            std::copy_n(m + 12, 12, v.backward);
            v.weight = m[24];
            v.scale = m[25];
            require(v.weight > 0 && v.weight <= 1 && v.scale > 0, "Invalid view contribution");
            peak = std::max(peak, v.weight);
        }
        data.fixed_scale = std::ldexp(1., 55) / (double(width) * height * count * peak);
        project(frame, data, parallax);
    }
    void gaussian(const py::object &pixels, const py::object &alpha, const py::object &depth,
                  const py::object &cube, bool guided, uintptr_t producer, const py::object &sky_pose) {
        drawing(guided);
        int h = frame.lens.h, w = frame.lens.w;
        auto tensor = [this](const py::object &obj, const std::vector<int> &shape) {
            require(obj.attr("is_cuda").cast<bool>() &&
                        obj.attr("device").attr("index").cast<int>() == gl.device &&
                        obj.attr("is_contiguous")().cast<bool>() &&
                        py::str(obj.attr("dtype")).cast<std::string>() == "torch.float32" &&
                        obj.attr("shape").cast<std::vector<int>>() == shape,
                    "Expected a contiguous CUDA float tensor on the current device");
            return reinterpret_cast<const float *>(obj.attr("data_ptr")().cast<uintptr_t>());
        };
        auto dims = pixels.attr("shape").cast<std::vector<int>>();
        require(dims.size() == 3 && (dims[2] == 3 || dims[2] == 4), "Invalid Gaussian raster");
        int channels = dims[2];
        auto *image = tensor(pixels, {h, w, channels});
        auto *a = tensor(alpha, {h, w});
        auto *z = depth.is_none() ? nullptr : tensor(depth, {h, w});
        require(guided || z || channels == 4, "Missing optical depth");
        int side = 0;
        const float *sky = nullptr;
        if (!cube.is_none()) {
            auto shape = cube.attr("shape").cast<std::vector<int>>();
            require(shape.size() == 4 && shape[3] > 0 && shape[3] <= 8192, "Invalid sky texture");
            side = shape[3];
            sky = tensor(cube, {1, 3, 6 * side, side});
        }
        Array<double> pose;
        const double *transform = nullptr;
        if (!sky_pose.is_none()) {
            pose = sky_pose.cast<Array<double>>();
            transform = checked_array(pose, {4, 4});
        }
        py::gil_scoped_release release;
        // Producer tensors stay alive until the consuming kernel finishes.
        // No CPU image and no cross-device copy are involved.
        RW(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(producer)));
        frame.gaussian(image, a, z, sky, side, guided, channels, transform);
        frame.sync();
        background = true;
    }
    void provided(const Array<uint8_t> &rgb, const Array<float> &depth, const Array<float> &alpha) {
        drawing();
        int h = frame.lens.h, w = frame.lens.w;
        frame.copy(reinterpret_cast<const uchar3 *>(checked_array(rgb, {h, w, 3})),
                   checked_array(depth, {h, w}), checked_array(alpha, {h, w}));
        background = true;
    }
    void actors(const Array<int> &ids, const Array<float> &features, const Array<int> &geometry,
                const Array<float> &poses) {
        drawing(true);
        auto n = ids.size();
        require(n <= 1024, "Too many dynamic actors");
        const float *table = checked_array(features, {n, 18});
        auto m = geometry.shape(0);
        const int *index = checked_array(geometry, {m, 2});
        const float *transforms = checked_array(poses, {m, 4, 4});
        std::vector<Actor> vehicles(n);
        std::vector<Instance> instances(m);
        for (int i = 0; i < n; ++i) {
            Actor &actor = vehicles[i];
            actor.id = ids.data()[i];
            auto *f = table + i * 18;
            std::copy_n(f, 3, actor.paint);
            std::copy_n(f + 3, 3, actor.eye);
            std::copy_n(f + 6, 9, actor.rays);
            actor.ground = f[15];
            actor.span_x = f[16];
            actor.span_y = f[17];
        }
        for (int i = 0; i < m; ++i) {
            auto &obj = instances[i];
            obj.mesh = &mesh(index[2 * i]);
            obj.slot = index[2 * i + 1];
            require(obj.slot >= 0 && obj.slot < n, "Invalid actor index");
            std::copy_n(transforms + 16 * i, 16, obj.transform.data());
        }
        py::gil_scoped_release release;
        raster->vehicles(frame, vehicles, instances);
        composed = true;
    }
    py::tuple skin(int slot, int actor, const Object &field, const Array<double> &pose, double gain,
                   const Array<double> &views, const Array<int> &extent) {
        drawing(true);
        require(composed && slot >= 0 && slot < int(frame.bounds.size()), "Unbound object");
        require(views.ndim() == 2 && views.shape(0) <= 3 && gain >= 0 && gain <= 1,
                "Invalid appearance views");
        Skin data{};
        data.samples = views.shape(0);
        data.bearing = gain;
        std::copy_n(checked_array(pose, {3, 4}), 12, data.camera);
        auto *m = checked_array(views, {data.samples, 13});
        auto *q = checked_array(extent, {data.samples, 3});
        for (int i = 0; i < data.samples; ++i, m += 13, q += 3) {
            auto &v = data.source[i];
            std::copy_n(m, 12, v.optical);
            v.score = m[12];
            v.h = q[0];
            v.w = q[1];
            v.offset = q[2];
            require(v.w > 0 && v.w <= 1920 && v.h > 0 && v.h <= 1920 && v.offset >= 0 &&
                        int64_t(v.offset) + v.h * v.w <= field.texels && v.score >= 0 && v.score <= 1,
                    "Invalid vehicle texture address");
        }
        Appearance result;
        {
            py::gil_scoped_release release;
            result = renderer.paint(frame, slot, actor, field, data);
        }
        return py::make_tuple(result.visible, result.skipped, result.weight, result.peak);
    }
    py::tuple diagnostic(bool final) {
        drawing(true);
        int h = frame.lens.h, w = frame.lens.w;
        frame.sync();
        if (final) {
            require(composed, "No dynamic layer");
            return py::make_tuple(read<uint8_t>(frame.output.rgb, h, w, 3),
                                  read<float>(frame.output.depth, h, w),
                                  read<int>(frame.output.ids, h, w));
        }
        return py::make_tuple(read<uint8_t>(frame.base.rgb, h, w, 3), read<float>(frame.base.depth, h, w),
                              read<float>(frame.base.alpha, h, w),
                              read<uint8_t>(frame.base.tags, h, w, 4));
    }
    py::tuple finish() {
        drawing(true);
        require(composed, "Missing final exposure");
        {
            py::gil_scoped_release release;
            frame.count();
            frame.encode();
        }
        auto &q = frame.stats;
        py::list bounds;
        for (const auto &v : frame.bounds)
            bounds.append(py::make_tuple(v.count, v.min_x, v.min_y, v.max_x, v.max_y));
        return py::make_tuple(py::bytes(reinterpret_cast<char *>(frame.jpeg.data()), frame.length),
                              py::make_tuple(q.finite, q.projected, q.sky, q.contact, q.context,
                                             q.parallax, q.filled, q.learned_missing, q.weight),
                              bounds);
    }
};

PYBIND11_MODULE(_roadworld_vision, m) {
    m.attr("source_key") = RW_VISION_KEY;
    py::class_<Object>(m, "Object")
        .def(py::init(
            [](const Array<float> &data, const Array<uint8_t> &colors, const Array<float> &prior) {
                auto n = data.shape(0), length = colors.shape(0);
                require(n <= 24000 && length <= 32000000, "Oversized object representation");
                auto *points = checked_array(data, {n, 16});
                auto *atlas = reinterpret_cast<const uchar4 *>(checked_array(colors, {length, 4}));
                auto *moments = reinterpret_cast<const float2 *>(checked_array(prior, {length, 2}));
                return std::make_unique<Object>(points, n, atlas, moments, length);
            }));
    py::class_<Contact>(m, "Contact")
        .def(py::init([](const Array<double> &points, const Array<int> &tri) {
            auto n = points.shape(0), m = tri.shape(0);
            require(n <= 32000000 && m <= 64000000, "Contact mesh exceeds the GPU geometry limit");
            auto *xyz = reinterpret_cast<const double3 *>(checked_array(points, {n, 3}));
            auto *ix = reinterpret_cast<const int3 *>(checked_array(tri, {m, 3}));
            return std::make_unique<Contact>(xyz, n, ix, m);
        }));
    py::class_<Donor>(m, "Donor").def(py::init(&donor));
    py::class_<Cloud>(m, "Cloud").def(py::init(&cloud));
    py::class_<Device>(m, "Device")
        .def(py::init<const std::string &>())
        .def_property_readonly("info", &Device::info)
        .def("bind", &Device::bind)
        .def("release", &Device::release)
        .def("begin", &Device::begin)
        .def("upload", &Device::upload)
        .def("drop", &Device::drop)
        .def("texture", &Device::texture)
        .def("environment", &Device::environment, py::arg("setup"), py::arg("bindings"),
             py::arg("materials"), py::arg("poses"), py::arg("shadows"), py::arg("layer") = 0,
             py::arg("fades") = py::none())
        .def("points", &Device::points)
        .def("contact", &Device::contact)
        .def("reproject", &Device::reproject)
        .def("gaussian", &Device::gaussian)
        .def("provided", &Device::provided)
        .def("actors", &Device::actors)
        .def("skin", &Device::skin)
        .def("diagnostic", &Device::diagnostic)
        .def("finish", &Device::finish);
}
} // namespace rw

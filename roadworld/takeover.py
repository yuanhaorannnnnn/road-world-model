"""Live interventions on a verified, directed-route traversal.

Never teleport to an interpolated playback pose. Reproduce every preceding
decision in the same simulator and keep that simulator alive at the chosen
control boundary. Neither images nor the recorded reference are control
inputs. An absent/mismatched commitment disables intervention.
"""
from __future__ import annotations

from copy import deepcopy
import struct
from threading import RLock

from .path_driver import PathDriver
from .protocol import RequestError, choice, control_request, fields
from .runtime import Session, CONTROL_MS
from .traversal import DECISION, TIMING, decision, initialise, sample, sample_digest, trace_digest


SCHEMA = "roadworld.takeover.v1"
SOURCES = ("reference","brake","manual")
# Bound work per request, irrespective of road length. The following request
# must acknowledge the number of ticks already computed.
RESTORE_CHUNK = 540


def action(payload):
    fields(payload,("mode","control"))
    mode=choice(payload.get("mode"),"mode",SOURCES)
    if mode=="manual":
        controls=payload.get("control")
        keys=("steering_rad","throttle","brake")
        fields(controls,keys)
        if set(controls)!=set(keys):
            raise RequestError("需要方向、油门与制动三项输入。")
        command=control_request(controls)
        return dict(mode=mode,control={k:getattr(command,k) for k in keys})
    if "control" in payload:
        raise RequestError("手动驾驶以外不能发送额外控制量。")
    return dict(mode=mode)


def _tick(value,limit):
    if type(value) is not int or not 0<=value<limit:
        raise RequestError("选择的控制时刻超出这条轨迹。")
    return value


class DisplayTrack:
    """Compare every selected browser column with the native control boundary.

    This table is only a witness. Its values must never feed the controller.
    Old recordings may omit the wheel centres entirely.
    """

    def __init__(self, catalogue):
        track=catalogue.doc["tracks"]["traverse"]
        self.columns=tuple(track["columns"])
        self.record=struct.Struct("<"+"f"*len(self.columns))
        self.raw=catalogue.read(track)

    def row(self,tick):
        pos=tick*self.record.size
        return dict(zip(self.columns,self.record.unpack_from(self.raw,pos)))

    def matches(self,tick,pose,hubs):
        values=dict(pose)
        for i,point in enumerate(hubs):
            for axis,component in zip("xyz",point):
                values[f"w{i}{axis}"]=component
        pos=tick*self.record.size
        try:
            state=self.record.pack(*(values[k] for k in self.columns))
        except (KeyError,OverflowError,struct.error):
            return False
        return state==self.raw[pos:pos+self.record.size]


class Takeover:
    def __init__(self, world, engines, at, *, instant=False):
        if engines is None or engines.route is None:
            raise RequestError("未提供有向路线或车辆动力学。",422)
        identity=engines.status["road"]
        if identity.get("id")!=world.key or identity.get("manifest_sha256")!=world.version:
            raise RequestError("动力学与当前世界版本不一致。",409)
        self.world=world.key
        self.version=world.version
        catalogue=world.district
        experiment=catalogue.doc["experiment"]
        self.table=experiment.get("boundaries")
        if not self.table:
            raise RequestError("这个版本没有逐步复核记录。",422)
        self.at=_tick(at,self.table["rows"])
        self.last=self.table["rows"]-1
        self.boundaries=catalogue.read(self.table)
        self.display=DisplayTrack(catalogue)
        spec=experiment["traverse"]
        self.driver=PathDriver(engines.route,end_m=spec["target_m"],cruise_mps=spec["requested_cruise_mps"])
        local=initialise(engines,spec["start_m"],spec["target_m"])
        self._digest=trace_digest()
        self._gate=RLock()
        self.closed=False
        self.commands=[]
        self.first_change=None
        self.first_unsupported_ms=None
        self.warning=None
        self.fault=None
        self.terminal=None
        self.current=None
        self.ready=False
        self.match=False
        self.instant=False
        self.sim=Session(local,"solo",sensors=False,on_physics_sample=self._capture)
        self.session_id=self.sim.session_id
        try:
            from .physics import has_set_state
            if instant and hasattr(self.sim.physics,"set_state") and has_set_state():
                self._init_instant()
            else:
                self._check()
        except Exception:
            self.sim.close()
            raise

    def _init_instant(self):
        r=self.display.row(self.at)
        qx,qy,qz,qw=r["qx"],r["qy"],r["qz"],r["qw"]
        # Vehicle2 forward axis is +X (lngAxis = ePosX).
        fx=1.0-2.0*(qy*qy+qz*qz)
        fy=2.0*(qx*qy+qw*qz)
        fz=2.0*(qx*qz-qw*qy)
        speed=max(0.0,float(r.get("speed",0.0)))
        omega=speed/0.343
        steer_norm=max(-1.0,min(1.0,float(r.get("steer",0.0))))
        ws=self.sim.physics.set_state(
            (r["x"],r["y"],r["z"]),
            (qx,qy,qz,qw),
            (fx*speed,fy*speed,fz*speed),
            (0.0,0.0,0.0),
            (omega,omega,omega,omega),
            steer=steer_norm,
            tick=self.at*5,
        )
        self.sim.tick=self.at
        self.sim.elapsed_ms=self.at*50
        self.sim.vehicle=ws.vehicle
        self.instant=True
        self.ready=True
        self.match=True
        self.common=self._digest.hexdigest()
        self._capture(self.sim)
        self._check()

    def close(self):
        with self._gate:
            if not self.closed:
                self.closed=True
                self.sim.close()

    def _capture(self,session):
        state,wheels=sample(session)
        sample_digest(self._digest,state,wheels)
        self.current=state
        self.hubs=wheels
        if state[0] and state[15]!=15 and self.first_unsupported_ms is None:
            self.first_unsupported_ms=state[0]

    def _check(self):
        tick=self.sim.tick
        if self.instant:
            self.match=(tick==self.at and self.first_change is None)
            warnings=[]
            if self.current and self.current[15]!=15:
                warnings.append("部分车轮离开主路面接触网")
            try:
                self.progress=self.driver.measure(self.sim.vehicle["position"])
            except ValueError:
                self.progress=None
                warnings.append("已偏离主线参考范围")
            self.warning=" · ".join(warnings)+"（可继续驾驶）" if warnings else None
            if self.sim.terminal:
                self.terminal=self.sim.terminal
            elif tick>=self.last:
                self.terminal="end_of_comparison"
            return
        start=tick*32
        self.match=self._digest.digest()==self.boundaries[start:start+32]
        if self.first_change is None and not self.match:
            self.fault=f"第 {tick} 个控制时刻的状态或决策与记录不一致，已停止接管。"
            raise RequestError(self.fault,409)
        if tick==self.at and not self.ready:
            self.ready=True
            self.common=self._digest.hexdigest()
        if self.sim.terminal:
            self.terminal=self.sim.terminal
        elif self.first_unsupported_ms is not None:
            self.terminal="wheel_query_miss"
        elif tick>=self.last:
            self.terminal="end_of_comparison"
        if not self.ready and self.terminal:
            self.fault="模拟在选定时刻前结束，无法恢复。"
            raise RequestError(self.fault,409)
        try:
            self.progress=self.driver.measure(self.sim.vehicle["position"])
        except ValueError:
            if not self.ready or self.first_change is None:
                self.fault="无法沿基准路线定位当前状态。"
                raise RequestError(self.fault,409) from None
            self.progress=None
            self.terminal=self.terminal or "reference_unavailable"

        if self.match and not self.display.matches(tick,self._pose(),self.hubs):
            self.fault=f"第 {tick} 个控制时刻的回放坐标与物理记录不一致。"
            raise RequestError(self.fault,409)

    def _pose(self):
        q=self.current
        p=self.progress
        return dict(seconds=q[0]/1000.,station=p.metres if p else None,left=p.lateral_m if p else None,
                    x=q[1],y=q[2],z=q[3],qx=q[4],qy=q[5],qz=q[6],qw=q[7],speed=q[8],steer=q[11],
                    throttle=q[12],brake=q[13],hits=q[15],contacts=q[16])

    def _advance(self,entry):
        sim=self.sim
        if self.terminal:
            raise RequestError("本次对照已结束。",409)
        reference=(self.driver.drive(sim.vehicle,self.progress)
                   if self.progress is not None
                   else dict(steering_rad=0.,throttle=0.,brake=0.))
        mode=entry["mode"]
        if mode=="manual":
            command=entry["control"]
        elif mode=="brake":
            # An explicit pedal intervention; the feedback steering continues.
            command=dict(reference,brake=.58,throttle=0.)
        else:
            command=reference
        before=sim.elapsed_ms
        changed=mode!="reference"
        if self.progress is not None:
            row=decision(before,self.progress,command)
            original=decision(before,self.progress,reference)
            changed=DECISION.pack(*row)!=DECISION.pack(*original)
            self._digest.update(DECISION.pack(*row))
        sim.advance({"control":command})
        if self.ready:
            if self.commands and self.commands[-1]["action"]==entry:
                self.commands[-1]["steps"]+=1
            else:
                self.commands.append(dict(tick=sim.tick-1,steps=1,action=entry))
            if self.first_change is None and changed:
                actual=sim.journal["actuation"][-1]
                self.first_change=dict(tick=sim.tick-1,command_ms=before,
                    effective_ms=round(actual["effective_time_s"]*1000)
                       if actual["effective_time_s"] is not None else None,
                    reference=reference,intervention=command)
        self._check()

    def request(self,body):
        fields(body,("tick","action","steps"))
        with self._gate:
            if self.closed or self.fault:
                raise RequestError(self.fault or "驾驶会话已关闭。",409)
            if _tick(body.get("tick"),self.last+1)!=self.sim.tick:
                raise RequestError("控制时刻已更新，请同步当前状态后重试。",409)
            if self.terminal:
                raise RequestError("本次对照已结束。",409)
            if not self.ready:
                if set(body)!={"tick"}:
                    raise RequestError("原轨迹尚未复现，不接受驾驶输入。",409)
                steps=min(RESTORE_CHUNK,self.at-self.sim.tick)
                cmd={"mode":"reference"}
            else:
                cmd=action(body.get("action"))
                steps=body.get("steps",1)
                if type(steps) is not int or not 1<=steps<=8:
                    raise RequestError("每次可前进 1 至 8 个控制周期。")
            try:
                for _ in range(steps):
                    self._advance(cmd)
                    if self.terminal:
                        break
            except Exception as exc:
                # A solver failure after a partial physics step cannot be retried.
                self.fault=self.fault or "当前物理步未完成，请重新选择接管点。"
                if isinstance(exc,RequestError):
                    raise
                raise RequestError(self.fault,409) from exc
            return self.snapshot()

    def snapshot(self):
        with self._gate:
            if self.fault or self.closed:
                raise RequestError(self.fault or "驾驶会话已关闭。",409)
            pose=self._pose()
            return dict(session_id=self.session_id,world=self.world,version=self.version,
                        wheel_centres=deepcopy(self.hubs),
                        at_tick=self.at,tick=self.sim.tick,end_tick=self.last,ready=self.ready,
                        terminal=self.terminal,warning=self.warning,instant=self.instant,
                        pose=pose,reference_match=self.match,
                        state_sha256=self._digest.hexdigest(),first_change=deepcopy(self.first_change),
                        first_unsupported_ms=self.first_unsupported_ms,timing_ms=TIMING.copy())

    def export(self):
        with self._gate:
            if not self.ready:
                raise RequestError("请先完成接管点复核。",409)
            result=self.snapshot()
            # Hub positions are already committed at full precision in the digest.
            del result["session_id"],result["wheel_centres"]
            return dict(schema=SCHEMA,world=self.world,version=self.version,at_tick=self.at,
                        instant=self.instant,prefix_sha256=self.common,
                        checkpoints_sha256=self.table["sha256"],
                        commands=deepcopy(self.commands),result=result)


def same_record(expected, recorded):
    """The browser writes 0.0 as 0. A boolean must never pass as either."""
    if type(expected) in (float,int):
        return type(recorded) in (float,int) and expected==recorded
    if type(expected) is not type(recorded):
        return False
    if isinstance(expected,dict):
        return expected.keys()==recorded.keys() and all(
            same_record(value,recorded[key]) for key,value in expected.items())
    if isinstance(expected,list):
        return len(expected)==len(recorded) and all(
            same_record(a,b) for a,b in zip(expected,recorded))
    return expected==recorded


def reproduce(world,engines,doc):
    """Local verification only. No solver state or camera assets are deserialized."""
    fields(doc,("schema","world","version","at_tick","instant","prefix_sha256","checkpoints_sha256","commands","result"))
    if (doc.get("schema")!=SCHEMA or doc.get("world")!=world.key or doc.get("version")!=world.version
            or not isinstance(doc.get("commands"),list)):
        raise RequestError("接管记录不属于此世界版本。",409)
    live=Takeover(world,engines,doc.get("at_tick"))
    try:
        if doc.get("checkpoints_sha256")!=live.table["sha256"]:
            raise ValueError("Changed traversal certificate")
        while not live.ready:
            live.request(dict(tick=live.sim.tick))
        if live.common!=doc.get("prefix_sha256"):
            raise ValueError("Could not verify the common drive")
        for item in doc["commands"]:
            fields(item,("tick","steps","action"))
            start=_tick(item.get("tick"),live.last+1)
            count=item.get("steps")
            if (start!=live.sim.tick or type(count) is not int or not 1<=count<=live.last-start):
                raise ValueError("Invalid or non-contiguous intervention")
            while count:
                n=min(count,8)
                live.request(dict(tick=live.sim.tick,action=item["action"],steps=n))
                if live.sim.tick!=start+n:
                    raise ValueError("Drive terminated before the recorded action ended")
                start+=n
                count-=n
        actual=live.export()
        if not same_record(actual,doc):
            raise ValueError("Replay changed the recorded commands or physical result")
        return actual["result"]
    finally:
        live.close()

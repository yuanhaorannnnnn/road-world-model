"""Version-bound requests for the closed-loop route viewer."""
from __future__ import annotations

from .protocol import RequestError, fields
from .takeover import Takeover, _tick


def handle(handler,method,path,params,world):
    app=handler.server.app
    if params!={"world":[world.key],"version":[world.version]} or not world.version:
        raise RequestError("接管需要明确的世界标识与版本。",409)
    if not world.manifest.get("district"):
        raise RequestError("当前世界没有可接管的全线记录。",404)
    if method=="POST" and handler.headers.get_content_type()!="application/json":
        raise RequestError("接管命令需要 JSON。",415)
    if method=="POST" and not path:
        body=handler._body(limit=2048)
        fields(body,("at_tick","instant"))
        instant=bool(body.get("instant",False))
        table=world.district.doc["experiment"].get("boundaries")
        if not table:
            raise RequestError("这个世界版本没有逐步复核记录。",422)
        tick=_tick(body.get("at_tick"),table["rows"])
        engines=world.for_dynamics(app.load_dynamics).engines

        def create():
            try:
                return Takeover(world,engines,tick,instant=instant)
            except RequestError:
                raise
            except (OSError,ValueError,KeyError) as error:
                raise RequestError("轨迹或道路资产有变化，请核对版本。",409) from error

        return handler._json(app.admit_session(world,create,channel="takeover"),201)
    if len(path)==1 and method=="DELETE":
        app.delete_session(path[0],world,channel="takeover")
        return handler._write(204,b"","application/json")
    if 1<=len(path)<=2:
        with app.session(path[0],world,channel="takeover") as live:
            if method=="GET" and len(path)==1:
                return handler._json(live.snapshot())
            if method=="GET" and path[1:]==["record"]:
                return handler._json(live.export())
            if method=="POST" and path[1:]==["advance"]:
                return handler._json(live.request(handler._body(limit=4096)))
    raise RequestError("未找到接管命令。",404)

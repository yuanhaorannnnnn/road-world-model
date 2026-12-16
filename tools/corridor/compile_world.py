"""Compile a local, offline Roadworld district from reviewed derivatives.

All inputs are local files. Do not contact a service, modify the source
archive, overwrite a package in place, or register the output remotely.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from roadworld.district.geometry import primitives, verified
from roadworld.district.package import CITY, INDEX, SCHEMA, Catalogue, linked_inputs
from roadworld.route import ReferenceRoute
from roadworld.scene import RoadSurface, file_sha256
from roadworld.traversal import CHECKPOINTS, DECISION_COLUMNS, SAMPLE_COLUMNS, TIMING, checkpoints


def _json(path):
    return json.loads(Path(path).read_bytes())


def _write(path,doc):
    Path(path).write_text(json.dumps(doc,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def _file(folder,name):
    p=Path(folder)/name
    return dict(key=name,bytes=p.stat().st_size,sha256=file_sha256(p))


def _track(folder,key,cols,*values):
    x=np.column_stack(values).astype("<f4")
    names=cols.split()
    if (len(names)!=x.shape[1] or len(names)!=len(set(names))
            or len(x)<2 or not np.isfinite(x).all() or np.any(np.diff(x[:,0])<=0)):
        raise ValueError(f"Invalid trace {key}")
    name="tracks/"+key+".bin"
    (folder/name).parent.mkdir(exist_ok=True)
    (folder/name).write_bytes(x.tobytes())
    return dict(_file(folder,name),columns=names,rows=len(x))


def _walk(doc):
    for rows in doc["layers"].values():
        yield from rows
    for rows in doc["trees"].values():
        yield from rows
    for node in doc["survey"]["nodes"].values():
        yield from node["levels"]


def _sources(folder):
    result={}
    for path in sorted((folder/"sources").glob("*.meta.json")):
        record=_json(path)
        if record.get("provenance") and record["sha256"]:
            result[path.name]=dict(url=record["url"],sha256=record["sha256"],
                                   dataset=record["provenance"],license=record["license"])
    for path in sorted((folder/"buildings").glob("*.citygml.zip.json")):
        city=_json(path)
        if file_sha256(path.with_suffix(""))!=city["sha256"]:
            raise ValueError("Changed national building tile")
        result[path.stem]=city
    for name,row in _json(folder/"sources"/"tiles-current.json").items():
        info=row["asset"]
        result[name]=dict(url=info["href"],sha256=info["file:checksum"][4:].lower())
    for name,row in _json(folder/"land"/"tiles.json").items():
        result[name]=dict(url=row["href"],sha256=row["file:checksum"][4:].lower())
    for path in sorted((folder/"sources").glob("land-swisstlmregio-*.json")):
        for item in _json(path)["features"]:
            for name,row in item["assets"].items():
                if (folder/"land"/name).is_file():
                    result[name]=dict(url=row["href"],sha256=row["file:checksum"][4:].lower())
    result["CHGeo2004.tif"]=dict(url="https://cdn.proj.org/ch_swisstopo_chgeo2004_ETRS89_LN02.tif",
                                  sha256=file_sha256(folder/"data"/"CHGeo2004.tif"))
    mesh=folder/"mesh"/"hashes.json"
    result["mesh"]=dict(url="https://data.stadt-zuerich.ch/dataset/geo_3d_mesh_2025_stadt_zuerich",
                        sha256=file_sha256(mesh),member_count=len(_json(mesh)))
    return result


def _context_sources(root, context, sources):
    manifest=root/"terrace"/"index.json"
    if file_sha256(manifest)!=context["overview_index_sha256"]:
        raise ValueError("Changed overview index")
    tiles=_json(manifest)
    if len(tiles)!=context["overviews"]:
        raise ValueError("Changed overview count")
    for key,row in tiles.items():
        if (not key or not key.replace("-","").replace("_","").isalnum() or
                key!=row["tile"] or file_sha256(root/"terrace"/(key+".head"))!=row["sha256"]):
            raise ValueError("Changed regional aerial overview")
    sources["regional_overviews"]=dict(
        sha256=context["overview_index_sha256"],members=tiles,
        scope="SWISSIMAGE embedded overviews only. sha256 commits prefix bytes; source_sha256 is STAC metadata.",
    )
    expected={r["source"] for r in context["inputs"]}
    observed={item["sha256"] for key,item in sources.items() if key.endswith(".citygml.zip")}
    for path in sorted((root/"urban").glob("*.citygml.zip.json")):
        record=_json(path)
        if record["sha256"] in expected:
            if record["sha256"]!=file_sha256(path.with_suffix("")):
                raise ValueError("Changed urban context input")
            sources[path.stem]=record
            observed.add(record["sha256"])
    if expected-observed:
        raise ValueError("Missing urban context inputs")


def _materials(source,city):
    rows=_json(source/"manifest.json")
    mapped={}
    out=city/"textures"
    out.mkdir()
    presets={"asphalt_02":"asphalt","worn_asphalt":"worn","brown_planks_04":"wood",
             "bark_brown_02":"bark","aerial_grass_rock":"grass",
             "clean_asphalt":"fine","concrete_pavement":"paver","gravel_stones":"ballast"}
    skies={"kloofendal_38d_partly_cloudy_puresky":"scattered","qwantani_afternoon_puresky":"fair"}
    for item in rows:
        name=item["file"]
        tag=item["key"]
        if file_sha256(source/name)!=item["sha256"] or item["license"]!="CC0":
            raise ValueError("Unverified PBR source")
        if name.endswith("_1k.hdr") and tag in skies:
            key=skies[tag]
            target=f"textures/{key}.hdr"
            shutil.copyfile(source/name,city/target)
        elif name.endswith("_1k.hdr") and tag=="kloppenheim_03_puresky":
            target="textures/sky.hdr"
            key="sky"
            shutil.copyfile(source/name,city/target)
            # Convert the same dome for the dependency-light CPU reader.
            import cv2

            radiance=cv2.imread(str(source/name),cv2.IMREAD_UNCHANGED)[:,:,::-1].clip(0,25)
            mapped_rgb=(np.minimum(1.,radiance*1.52/(1.+radiance*1.35))**.4545)*255.
            Image.fromarray(np.rint(mapped_rgb).astype(np.uint8)).save(city/"textures/dome.jpg",
                                                                          quality=94,subsampling=0)
            mapped["dome"]=dict(_file(city,"textures/dome.jpg"),credit=item["source"],
                                input_sha256=item["sha256"],license=item["license"])
        elif tag in presets and name.endswith(".jpg"):
            mode=next((m for m in ("diff","nor_gl","rough")if f"_{m}_"in name),None)
            if not mode or (tag=="worn_asphalt" and mode!="diff"):
                continue
            key=presets[tag]+"_"+mode
            target=f"textures/{key}.jpg"
            # Derivative resolution for the realtime viewport; the original
            # tiling sources are used in Blender and remain in the archive.
            with Image.open(source/name) as texture:
                edge=1024 if tag in ("asphalt_02","worn_asphalt","clean_asphalt","concrete_pavement","gravel_stones") else 512
                texture.thumbnail((edge,edge),resample=Image.Resampling.LANCZOS)
                texture.convert("RGB").save(city/target,quality=93,subsampling=0)
        else:
            continue
        mapped[key]=dict(_file(city,target),credit=item["source"],
                         input_sha256=item["sha256"],license=item["license"])
    return mapped


def _replay(city,road,trial,tracks,first,repeat,comparison):
    """Check the dynamics basis and repetition before offering a replay."""
    source=_json(trial/"manifest.json")
    bound=(road["calibration"],road["contact"]["mesh"],road["contact"]["coverage"])
    if (road["spawn"]!=source["spawn"] or
            any(road["derived_sha256"][name]!=source["derived_sha256"][name] for name in bound)):
        raise ValueError("Trajectory generated on a different road")
    a,b=(_json(folder/"report.json") for folder in (first,repeat))
    version=file_sha256(trial/"manifest.json")
    for folder,rep in ((first,a),(repeat,b)):
        if (rep["finish"]!="stopped_after_end" or rep["world_version"]!=version
                or rep["world"]!=source["id"] or rep["trace_sha256"]!=file_sha256(folder/"trace.npz")):
            raise ValueError("Incomplete or changed traversal")
    if {k:v for k,v in a.items()if k not in ("wall_s","trace_sha256")}!={
            k:v for k,v in b.items()if k not in ("wall_s","trace_sha256")}:
        raise ValueError("Traversal differs")
    with np.load(first/"trace.npz")as f,np.load(repeat/"trace.npz")as g:
        for key in ("physics","decisions","wheel_centres"):
            if (not np.array_equal(f[key],g[key]) or
                    sha256(np.ascontiguousarray(f[key],dtype="<f8").tobytes()).hexdigest()!=a[key+"_sha256"]):
                raise ValueError("Traversal sample mismatch")
        state=f["physics"]
        ctrl=f["decisions"]
        wheels=f["wheel_centres"]
        if (a["timing_ms"]!=TIMING or tuple(a["decision_columns"])!=DECISION_COLUMNS
                or tuple(a["physics_columns"])!=SAMPLE_COLUMNS or a["physics_samples"]!=len(state)
                or a["decisions"]!=len(ctrl)):
            raise ValueError("Unexpected traversal sample layout")
        boundary_digests=checkpoints(state,ctrl,wheels)
    idx=np.searchsorted(state[:,0],ctrl[:,0])
    if not np.array_equal(state[idx,0],ctrl[:,0]):
        raise ValueError("Missing physics sample at control tick")
    pose=state[idx]
    tracks["traverse"]=_track(city,"traverse",
        "seconds station left x y z qx qy qz qw speed steer throttle brake hits contacts "
        "w0x w0y w0z w1x w1y w1z w2x w2y w2z w3x w3y w3z",
        pose[:,0]/1000.,ctrl[:,1:3],pose[:,1:9],pose[:,11:14],pose[:,15:17],wheels[idx].reshape(len(pose),12))
    key="tracks/boundaries.bin"
    (city/key).write_bytes(boundary_digests)
    boundary=dict(_file(city,key),schema=CHECKPOINTS,rows=len(ctrl),stride=32)
    summary=_json(comparison/"summary.json")
    reports=[(comparison/"reports"/f"{i}-0001.json").read_bytes() for i in (1,2)]
    if reports[0]!=reports[1] or not summary["identical"] or not summary["all_completed"]:
        raise ValueError("Paired comparison differs")
    record=json.loads(reports[0])
    digest=sha256(reports[0]).hexdigest()
    if (record["version"]!=version or record["world"]!=source["id"]
            or digest!=summary["checks"][0]["report_sha256"] or record["inputs"]!=summary["maneuver"]):
        raise ValueError("Comparison belongs to a different trial")
    audit=_json(comparison/"divider.json")
    if "divider" in audit:
        line=audit["divider"]
        s,x,y,nx,ny=np.asarray(line["samples"],dtype=float).T
        if not np.all(np.diff(s)>0) or not np.allclose(nx**2+ny**2,1.):
            raise ValueError("Invalid divider tangent frame")
        # Crossfall matters. A shift of only one metre can put a line drawn
        # at the height of the guide below the actual asphalt.
        surface=RoadSurface(trial/source["contact"]["coverage"])
        line["height_m"]={}
        for shift in (0,1,-1):
            z,_=surface.heights(np.column_stack((x+nx*shift,y+ny*shift)))
            line["height_m"][str(shift)]=[round(float(h),5) if np.isfinite(h) else None for h in z]
    tests={}
    for name in ("approach","early_brake"):
        run=record["runs"][name]
        if any(r["trajectory_sha256"]!=run["trajectory_sha256"]for r in audit["runs"][name]):
            raise ValueError("Spatial audit belongs to a different trajectory")
        data=[]
        for row in run["frames"]:
            data.append([row["t"],row["ego_station_m"],*row["ego"],*row["npc"],row["speed"],
                         row["gap"],row["brake"],row["throttle"],row["npc_offset_m"],row["steering_rad"]])
        tracks[name]=_track(city,name,
                 "seconds station x y z qx qy qz qw ox oy oz oqx oqy oqz oqw speed gap brake throttle offset steer",
                 data)
        tests[name]={k:run[k]for k in ("events","termination","trajectory_sha256","min_gap")}
    return dict(trial_version=version,boundaries=boundary,traverse={k:v for k,v in a.items()if k not in (
                "decision_columns","physics_columns","wheel_order","wall_s")},
                comparison=dict(sha256=digest,inputs=record["inputs"],identical=True,runs=tests,
                                dt=record["physics_step_s"],delay=record["actuator_delay_s"],
                                gap_basis=record["gap_basis"],crossing=audit))


def _plates(photos,city):
    index={}
    (city/"views").mkdir()
    for record in photos:
        tag=record["id"]
        if not tag.replace("-","").isalnum() or tag in index:
            raise ValueError("invalid plate ID")
        path=record["file"]
        key=f"views/{tag}.jpg"
        with Image.open(path)as img:
            img=img.convert("RGB")
            img.save(city/key,quality=95,subsampling=0)
            size=img.size
            # The filmstrip can span many locations. Load a small image
            # per visible stop, and full-size evidence for the active pair.
            img.thumbnail((360,216),resample=Image.Resampling.LANCZOS)
            thumb=f"stills/{tag}.jpg"
            (city/"stills").mkdir(exist_ok=True)
            img.save(city/thumb,quality=89)
        index[tag]=dict(_file(city,key),thumbnail=_file(city,thumb),name=record["name"],station=record["station"],size=size,
                        medium=record.get("medium","cycles"),input_sha256=file_sha256(path),
                        pose=record.get("pose"),caption=record.get("caption",""))
        if "compare" in record:
            index[tag]["compare"]=record["compare"]
        if "parking_id" in record:
            index[tag]["parking_id"]=record["parking_id"]
    for name,row in index.items():
        if "compare" not in row:
            continue
        other=index[row["compare"]]
        a,b=row["size"],other["size"]
        if (name==row["compare"] or "compare" in other or not row["pose"]
                or row["pose"]!=other["pose"] or a[0]*b[1]!=a[1]*b[0]):
            raise ValueError("Plate comparison requires the same lens, pose and aspect")
    return index


def _audit(qa,paint,diagnostics):
    checks=_json(qa/"geometry"/"surface.json")
    stripes=_json(paint/"marking-review.json")
    error={k:stripes[k]for k in ("left_shift","right_shift","reference")}
    profile=[]
    for row in stripes["stations"]:
        profile.append([row["station_m"],row.get("median_error_m")])
    surface={k:v["different_strip"]["fitted"] for k,v in checks["laser"].items()}
    degrees={k:_json(qa/f"{k}-14.json")for k in ("municipal","drive")}
    drape={}
    for path in sorted(diagnostics.glob("delta-*.json")):
        a=_json(path)
        drape[path.stem[len("delta-"):]]=a["road_minus_contact_m"]
    return dict(height=surface,overhead=degrees,road=drape,paint=error,
                checks=profile,basis=stripes["basis"],branches=_json(diagnostics/"branches.json"))


def _geometry(folder,district):
    doc={}
    doc["layers"]={k:list(_json(folder/f"{k}.json").values())for k in (
        "ground","buildings","details","shore","places","water","relief","fringe","harbour","planting")
        if (folder/f"{k}.json").is_file()}
    doc["trees"]=_json(folder/"trees.json")
    doc["instances"]=[{k:t[k]for k in ("id","family","base_m","scale_m","angle_rad","species")}
                      for t in _json(folder/"avenues.json")["records"]]
    doc["survey"]=_json(folder/"capture.json")
    summary=dict(structures=Counter(),trees=len(doc["instances"]),
        fittings=_json(folder/"details-source.json")["counts"],
        banks=_json(folder/"shore-source.json")["counts"],
        moored_candidates=len(_json(folder/"harbour-source.json")))
    for q in _json(folder/"architecture.json"):
        if "transit" in q:
            record = q["transit"]
            key = record["stop_id"]
            row = summary.setdefault("transit", {}).setdefault(key, {
                "name": record["name"], "components": [], "reference_offsets_m": [],
            })
            if row["name"] != record["name"] or q["id"] in row["components"]:
                raise ValueError("Unauditable transit record")
            row["components"].append(q["id"])
            row["reference_offsets_m"].append(record["distance_m"])
        if q.get("interpreted_landmark") and q["interpreted_landmark"] not in _json(folder/"places.json"):
            raise ValueError("Missing landmark replacement")
        summary["structures"].update(dict(footprints=1,facades=q["rectified"],
                                  openings=q["opening_candidates"],
                                  photographed=int(q["rectified"]>0),
                                  buildings=int(q["category"].startswith("BB"))))
    if (folder/"fringe-source.json").is_file():
        records=_json(folder/"fringe-source.json")
        summary["boundaries"]=[{k:v for k,v in r.items()if k not in ("asset_ids","egids")} |
                              {"federal_solids":len(r.get("asset_ids",[]))}for r in records]
    summary["canopy_candidates"]=sum(t["id"].startswith("laser.")for t in doc["instances"])
    doc["summary"]=summary
    for row in _walk(doc):
        if not row["key"].endswith(".glb"):
            raise ValueError("Only GLB blocks are supported")
        raw=verified(folder,row)
        model=primitives(raw)
        row["materials"]=sorted({p.label for p in model})
        if (row["vertices"]!=sum(len(p.xyz)for p in model)
                or row["faces"]!=sum(len(p.indices)for p in model)):
            raise ValueError("Inconsistent geometry metadata")
        out=district/row["key"]
        out.parent.mkdir(exist_ok=True,parents=True)
        out.write_bytes(raw)
    return doc


def compile_district(output,site,origin,*,world_id,title,label,chapters,geometry,returns,trial,
                     runs,pair,photos,quality,paint,diagnostics,materials,inspection=None,elevations=None,structure_views=None,progress=lambda s:None):
    """The manifest digest commits the complete catalogue and replay.

    The trace is from an already verified *physical* package. Including
    the hash of the delivered manifest in its own trace would be cyclic.
    Re-verify the trajectory against the final world as a separate check.
    """
    folder=Path(output)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Write a new district version instead of replacing an existing one")
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix=".district-build-") as tmp:
        out=Path(tmp)/world_id
        if (Path(world_id).name!=world_id or world_id.startswith(".") or "/" in world_id
                or not world_id or "\\" in world_id):
            raise ValueError("Expected one local district directory")
        city=out/CITY
        city.mkdir(parents=True)
        inputs=_json(trial/"manifest.json")
        lidar=_json(returns/"lidar.json")
        road=dict(schema_version=1,id=world_id,title=title,unit="m",handedness="right",
                  calibration="calibration.json",default_path="route",spawn=inputs["spawn"],
                  contact=inputs["contact"],lidar=lidar,route_length_m=inputs["route_length_m"],
                  rgb=dict(renderer="district",source_camera_id="front",colors=True,
                      validity="Rendered estimated surfaces and image colours. LiDAR uses separate observed returns."))
        for name in ("contact_mesh.npz","coverage.npz","calibration.json"):
            if inputs["derived_sha256"][name]!=file_sha256(trial/name):
                raise ValueError(f"Changed physical asset {name}")
            shutil.copyfile(trial/name,out/name)
        if lidar["surface"]!="visible_surface.npz":
            raise ValueError("Expected classified survey discs")
        shutil.copyfile(returns/lidar["surface"],out/lidar["surface"])
        road["derived_sha256"]={f.name:file_sha256(f)for f in out.iterdir() if f.is_file()}
        sources=_sources(site.root)
        extension=getattr(site, "extension", None)
        if extension and extension.enabled:
            if file_sha256(site.root / "mesh/context.json") != extension.receipt["sha256"]:
                raise ValueError("Side-street extent changed while building")
            sources["side_streets"]=extension.receipt
        context=None
        if structure_views is not None:
            from .structure_index import bind as attach_structures,source as registry_source
            registry=registry_source(site.root,geometry)
            if registry:
                sources["building-register"]=registry
        if (geometry/"context-source.json").is_file():
            context=_json(geometry/"context-source.json")
            _context_sources(site.root,context,sources)
        extra=[]
        if inspection is not None:
            from .inspection import install, iter_assets
            audit,comparison,evidence=install(inspection,city,site,pair/"divider.json")
            extra=list(iter_assets(audit))
            sources.update(evidence)
        road["source"]=dict(dataset=label,source_id=world_id,synthetic=False,sha256=sha256(
                json.dumps(sources,sort_keys=True,separators=(",",":")).encode()).hexdigest())
        _write(out/"provenance.json",sources)
        progress("copying and verifying self-contained blocks")
        doc=_geometry(geometry,city)
        if structure_views is not None:
            table,structure_totals=attach_structures(geometry,city,structure_views,registry,site,origin)
            doc["structures"]=table
            extra.append(table["openings"])
            progress(("building register",structure_totals))
        if elevations is not None:
            from .register import write_comparison
            from .elevation_audit import audit as check_elevations

            book,linked=write_comparison(*elevations,city,doc,origin)
            doc["elevations"]=book
            extra.extend(linked)
            progress(("elevations",check_elevations(book,lambda row:verified(city,row))))
        if context:
            doc["summary"]["regional_context"]=context
        doc["textures"]=_materials(materials,city)
        chart=geometry/"atlas.json"
        if chart.is_file():
            atlas=_json(chart)
            target="textures/atlas.jpg"
            shutil.copyfile(geometry/"atlas.jpg",city/target)
            asset=_file(city,target)
            if asset["sha256"]!=atlas["sha256"] or list(origin)!=atlas["origin"]:
                raise ValueError("Changed map or origin")
            doc["textures"]["atlas"]=dict(asset,**{k:v for k,v in atlas.items() if k!="sha256"})
        doc["plates"]=_plates(photos,city)
        poster=doc["plates"]["cover"]
        shutil.copyfile(city/poster["key"],out/"poster.jpg")
        doc["tracks"]=tracks={}
        rig=_json(out/"calibration.json")
        coords=rig["route_xyz_m"]
        reference=ReferenceRoute(coords,(road["spawn"]["x_m"],road["spawn"]["y_m"]))
        tracks["guide"]=_track(city,"guide","survey station x y z yaw",
                               rig["survey_station_m"],reference.s,coords,reference.heading)
        doc["experiment"]=_replay(city,road,trial,tracks,*runs,pair)
        extra.append(doc["experiment"]["boundaries"])
        doc["proof"]=_audit(quality,paint,diagnostics)
        from .axis_sections import attach as attach_sections
        sections = attach_sections(city, diagnostics, doc)
        if sections is not None:
            extra.append(sections)
        from .roof_sections import attach as attach_profiles
        profiles = attach_profiles(city,diagnostics,doc,sources,origin)
        if profiles is not None:
            extra.extend([profiles, profiles["crossings"], *profiles["plates"]])
            progress(("roof profiles",len(profiles["lines"]),profiles["rows"]))
        # Bind the actual moving model to each new package. Old districts
        # can still use the application kit, without a registration claim.
        from .rig_audit import inspect, measure
        rig=Path(__file__).resolve().parents[2]/"web/preview/roadplay.glb"
        (city/"vehicles").mkdir()
        body="vehicles/replay.glb"
        payload=rig.read_bytes()
        (city/body).write_bytes(payload)
        doc["rig"]=dict(_file(city,body),**inspect(payload))
        registration,table=measure(doc,lambda row:verified(city,row),out/road["contact"]["coverage"])
        target="tracks/sections.bin"
        (city/target).write_bytes(table)
        registration["sections"]=_file(city,target)
        doc["proof"]["wheel_alignment"]=registration
        extra.extend([doc["rig"],registration["sections"]])
        progress(("wheel registration",registration["displayed_asphalt"].get("p95_abs_m")))
        if inspection is not None:
            doc["inspection"]=audit
            doc["proof"]["second_view"]=comparison
        credit=site.root/"sources"/"regio-attribution.json"
        if credit.is_file():
            doc["proof"]["regional_attribution"]=_json(credit)
        doc["proof"]["source_inventory_sha256"]=file_sha256(out/"provenance.json")
        doc["origin"]=np.asarray(origin).tolist()
        from .cycle_checks import install as attach_parking
        attach_parking(doc,geometry,site,sources,lambda row:verified(city,row))
        from .rail_checks import attach as attach_railway
        extra.extend(attach_railway(city,geometry,doc,site,origin,sources,lambda row:verified(city,row)))
        if "railway" in doc["proof"]:
            progress(("rail observations",doc["proof"]["railway"]["rows"]))
        doc["light"]=dict(azimuth_from_east_deg=211.,altitude_deg=33.)
        doc["chapters"]=chapters
        doc["reference"]=dict(horizontal="EPSG:2056",vertical="LN02",unit="m",up="+Z")
        height=doc["proof"]["height"]["centre_band_1m"]
        road["evidence"]=dict(reference="same aerial survey / reserved flight strips within 1 m of guide",
                candidate_points=height["requested"],covered_points=height["supported"],
                absolute_p95_m=height["p95_abs_m"])
        doc["id"]=world_id
        doc["schema"]=SCHEMA
        doc["bindings"]=linked_inputs(road)
        extra.extend(row["thumbnail"] for row in doc["plates"].values())
        assets=[*extra,*_walk(doc),*doc["textures"].values(),*doc["tracks"].values(),*doc["plates"].values()]
        meta=dict(schema=SCHEMA,label=label,survey_length_m=chapters[-1]["to_m"],
                  entry_m=road["spawn"]["source_station_m"],chapters=[c["name"]for c in chapters],
                  asset_count=len(assets),asset_bytes=sum(r["bytes"]for r in assets))
        doc["meta"]=road["district"]=meta
        _write(out/INDEX,doc)
        for k in ("provenance.json",INDEX,"poster.jpg"):
            road["derived_sha256"][k]=file_sha256(out/k)
        _write(out/"manifest.json",road)
        catalogue=Catalogue(out,road)
        catalogue.verify_presence()
        progress(("complete",meta,doc["summary"]))
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        out.rename(folder)
        return file_sha256(folder/"manifest.json")


def shore_chapters(site):
    from .zurich import STREETS

    labels=[
        ("Tiefenbrunnen",64.,0.,"港池、高架与铁路并行。"),
        ("Zürichhorn",1255.,765.,"林荫大道穿过住宅街区。"),
        ("Utoquai",2243.,site.chapters[1],"两座历史酒店与临湖浴场。"),
        ("Bellevue",2759.,2474.,"歌剧院、广场和交叠的电车线路。"),
        ("Quaibrücke",2907.,site.chapters[2],"沿桥面跨过利马特河出湖口。"),
        ("Bürkliplatz",3114.,site.chapters[3],"码头前的环路与城市广场。"),
        ("General-Guisan-Quai",3466.,site.chapters[4],"从运河桥驶向西岸林荫路。"),
        ("Mythenquai",4292.,site.chapters[5],"港池与水边步道。"),
        ("Landiwiese",5136.,4788.,"草坪、树冠与人行天桥。"),
        ("Wollishofen",5733.,5345.,"铁路平交道口和车站。"),
        ("Seestrasse",6556.,site.chapters[6],"沿坡地和铁路前往市界。"),
    ]
    result=[]
    for i,(name,focus,start,caption) in enumerate(labels):
        end=labels[i+1][2]if i+1<len(labels)else site.axis.length
        street=STREETS[int(np.searchsorted(site.chapters,focus))-1]
        result.append(dict(name=name,focus_m=focus,from_m=float(start),to_m=float(end),
                           road=street,caption=caption))
    return result

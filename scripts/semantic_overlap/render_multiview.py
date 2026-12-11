"""Standalone PartField multiview renderer: numpy, trimesh, vtk, pillow."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
import vtk
from PIL import Image, ImageDraw
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

PALETTE = np.array([
    [31,119,180], [255,127,14], [44,160,44], [214,39,40],
    [148,103,189], [140,86,75], [227,119,194], [127,127,127],
    [188,189,34], [23,190,207], [174,199,232], [255,187,120],
    [152,223,138], [255,152,150], [197,176,213], [196,156,148],
    [247,182,210], [199,199,199], [219,219,141], [158,218,229],
], dtype=np.uint8)


def capture(window):
    filt = vtk.vtkWindowToImageFilter()
    filt.SetInput(window)
    filt.SetInputBufferTypeToRGB()
    filt.ReadFrontBufferOff()
    filt.Update()
    image = filt.GetOutput()
    w, h, _ = image.GetDimensions()
    rgb = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(h,w,3)
    return np.flipud(rgb).copy()


def contact_sheet(paths, dest, tile=320, cols=6):
    rows = (len(paths)+cols-1)//cols
    sheet = Image.new("RGB", (cols*tile, rows*(tile+24)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (path, elev, azim) in enumerate(paths):
        x,y = (i%cols)*tile, (i//cols)*(tile+24)
        with Image.open(path) as src:
            im = src.convert("RGB")
            im.thumbnail((tile,tile))
            sheet.paste(im, (x+(tile-im.width)//2,y+24))
        draw.text((x+7,y+5), f"{path.stem} | el={elev:g} az={azim:g}", fill="black")
    sheet.save(dest)


def select_views(counts, max_views, min_pixels, min_fraction):
    """Greedily cover regions, then improve their best qualified observations."""
    fractions = counts / counts.sum(axis=0)
    usable = (counts >= min_pixels) & (fractions >= min_fraction)
    quality = np.where(usable, counts / np.maximum(counts.max(axis=1, keepdims=True), 1), 0)
    best = np.zeros(len(counts))
    selected = []
    for _ in range(max_views):
        gains = np.maximum(quality - best[:, None], 0)
        new_regions = (usable & (best[:, None] == 0)).sum(axis=0)
        view = max(range(counts.shape[1]), key=lambda v: (new_regions[v], gains[:, v].sum()))
        if not gains[:, view].any():
            break
        selected.append(view)
        best = np.maximum(best, quality[:, view])
    # Supply a global context even when no region clears the thresholds.
    if not selected:
        selected.append(int(counts.sum(axis=0).argmax()))
    return selected, usable


def write_highlights(out, selected, original_ids, counts, usable):
    entries = []
    for region, original_id in enumerate(original_ids):
        images = []
        for view in selected:
            if counts[region, view] == 0:
                continue
            name = f"view_{view:02d}.png"
            with Image.open(out / "rgb" / name) as src:
                rgb = np.array(src)
            with Image.open(out / "region_ids" / name) as src:
                mask = np.array(src)
            # Retain geometry shading in both the target and its neutral context.
            shade = rgb.max(axis=2) / 255.0
            neutral = (145 + 90 * shade).astype(np.uint8)
            highlight = np.repeat(neutral[:, :, None], 3, axis=2)
            target = mask == region + 1
            highlight[target] = (0.55 + 0.45 * shade[target, None]) * [255, 96, 25]
            highlight[mask == 0] = 255
            path = Path("highlights") / f"partfield_{original_id}" / name
            (out / path.parent).mkdir(parents=True, exist_ok=True)
            Image.fromarray(highlight).save(out / path)
            images.append({"view": view, "path": str(path), "qualified": bool(usable[region, view])})
        entries.append({"region_id": region, "partfield_id": int(original_id), "images": images,
                        "covered": any(item["qualified"] for item in images)})
    return entries


def render(mesh_path, label_path, out, size=768, step=45, up_axis="-y",
           max_views=3, min_pixels=256, min_fraction=0.05):
    mesh = trimesh.load(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Expected one triangular mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    raw = np.load(label_path, allow_pickle=False)
    if raw.shape != (len(faces),) or not np.issubdtype(raw.dtype,np.integer):
        raise ValueError("Expected one integer label per input face")
    if len(vertices)==0 or len(faces)==0 or not np.isfinite(vertices).all():
        raise ValueError("Empty or invalid mesh")
    original_ids, ids = np.unique(raw,return_inverse=True)
    k = len(original_ids)
    if not 1 <= k <= len(PALETTE):
        raise ValueError(f"Palette supports 1-{len(PALETTE)} regions, found {k}")
    if not 0 < step <= 360 or size < 64:
        raise ValueError("Invalid azimuth step or image size")
    if max_views < 1 or min_pixels < 1 or not 0 <= min_fraction <= 1:
        raise ValueError("Invalid selection budget or visibility thresholds")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory for this render")
    out.mkdir(parents=True,exist_ok=True)
    (out/"rgb").mkdir(exist_ok=True)
    (out/"region_ids").mkdir(exist_ok=True)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices,deep=True))
    cells = vtk.vtkCellArray()
    for face in faces:
        cells.InsertNextCell(3)
        for v in face:
            cells.InsertCellPoint(int(v))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    # Encode each compact region as a unique flat RGB color. Codes are
    # separated by 11 levels to detect unexpected antialiasing/color changes.
    codes = np.zeros((k,3),dtype=np.uint8)
    codes[:,0] = 11*np.arange(1,k+1)
    codes[:,1] = 127
    codes[:,2] = 231
    for name,colors in (("display_rgb",PALETTE[ids]),("id_rgb",codes[ids])):
        arr = numpy_to_vtk(colors,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR)
        arr.SetName(name)
        poly.GetCellData().AddArray(arr)

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOn()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.SetScalarModeToUseCellFieldData()
    mapper.SetColorModeToDirectScalars()
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetAmbient(0.45)
    prop.SetDiffuse(0.55)
    prop.SetSpecular(0)
    prop.BackfaceCullingOff()
    renderer = vtk.vtkRenderer()
    renderer.AddActor(actor)
    renderer.SetUseFXAA(False)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    window.SetSize(size,size)
    window.AddRenderer(renderer)
    if hasattr(window,"SetUseSRGBColorSpace"):
        window.SetUseSRGBColorSpace(False)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    center = (vertices.min(0)+vertices.max(0))/2
    radius = np.linalg.norm(vertices-center,axis=1).max()
    if radius <= 0:
        raise ValueError("Degenerate bounding sphere")
    axis = "xyz".index(up_axis.lstrip("-"))
    up = np.eye(3)[axis] * (-1 if up_axis.startswith("-") else 1)
    h1 = np.eye(3)[(axis+1)%3]
    h2 = np.cross(up,h1)
    views = [(el,az) for el in (-45,0,45) for az in range(0,360,step)]
    views += [(-90,0),(90,0)]
    counts = []
    records = []
    paths = []
    try:
        for i,(el,az) in enumerate(views):
            theta,phi = np.deg2rad([az,el])
            direction = np.cos(phi)*(np.cos(theta)*h1+np.sin(theta)*h2)+np.sin(phi)*up
            nominal_up = h1 if abs(el) == 90 else up
            right = np.cross(nominal_up, direction)
            right /= np.linalg.norm(right)
            vertical = np.cross(direction, right)
            basis = np.stack([right, vertical])
            projected = (vertices - center) @ basis.T
            midpoint = (projected.min(0) + projected.max(0)) / 2
            focal = center + midpoint @ basis
            scale = max(np.ptp(projected, axis=0).max() * 0.55, radius * 1e-6)
            camera.SetFocalPoint(*focal)
            camera.SetParallelScale(scale)
            camera.SetPosition(*(focal+3*radius*direction))
            camera.SetViewUp(*vertical)
            renderer.ResetCameraClippingRange()

            mapper.SelectColorArray("display_rgb")
            prop.LightingOn()
            renderer.SetBackground(1,1,1)
            window.Render()
            rgb = capture(window)
            rgb_path = out/"rgb"/f"view_{i:02d}.png"
            Image.fromarray(rgb).save(rgb_path)
            paths.append((rgb_path,el,az))

            mapper.SelectColorArray("id_rgb")
            prop.LightingOff()
            renderer.SetBackground(0,0,0)
            window.Render()
            id_rgb = capture(window)
            mask = np.zeros(id_rgb.shape[:2],dtype=np.uint8)
            valid = np.all(id_rgb==0,axis=-1)
            for region,code in enumerate(codes):
                hit = np.all(id_rgb==code,axis=-1)
                mask[hit] = region+1
                valid |= hit
            if not valid.all():
                raise RuntimeError(f"View {i}: unexpected ID-pass pixel colors; check rendering backend")
            if not mask.any():
                raise RuntimeError(f"View {i}: empty foreground")
            Image.fromarray(mask).save(out/"region_ids"/f"view_{i:02d}.png")
            visible = np.bincount(mask.ravel(),minlength=k+1)[1:]
            counts.append(visible)
            records.append({"view":i,"elevation":el,"azimuth":az,
                            "position":list(camera.GetPosition()),
                            "up":list(camera.GetViewUp()),
                            "focal_point":focal.tolist(), "parallel_scale":float(scale),
                            "visible_pixels":visible.tolist()})
            print(f"View {i:02d}: {visible.sum()} foreground pixels",flush=True)
    finally:
        window.Finalize()
    matrix = np.stack(counts,axis=1)  # regions x cameras
    np.save(out/"visibility_counts.npy",matrix)
    fractions = matrix / matrix.sum(axis=0,keepdims=True)
    np.save(out/"visibility_fractions.npy",fractions)
    contact_sheet(paths,out/"contact_sheet.png")
    selected, usable = select_views(matrix, max_views, min_pixels, min_fraction)
    contact_sheet([paths[i] for i in selected], out/"selected_views.png", cols=len(selected))
    highlights = write_highlights(out, selected, original_ids, matrix, usable)
    (out/"metadata.json").write_text(json.dumps({
        "mesh":str(mesh_path),"labels":str(label_path),"up_axis":up_axis,
        "mesh_sha256":hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "labels_sha256":hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "size":size,"center":center.tolist(),"radius":float(radius),
        "regions":[{"region_id":i,"partfield_id":int(r),
                    "mask_value":i+1,"color_rgb":PALETTE[i].tolist(),
                    "faces":int((ids==i).sum())} for i,r in enumerate(original_ids)],
        "views":records,
        "selection":{"views":selected, "max_views":max_views, "min_pixels":min_pixels,
                     "min_foreground_fraction":min_fraction, "regions":highlights},
    },indent=2)+"\n")
    print("Saved:",out/"contact_sheet.png")
    print("Visibility matrix:",matrix.shape)
    if np.any(matrix.sum(axis=1)==0):
        print("WARNING: invisible regions:",np.flatnonzero(matrix.sum(axis=1)==0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--size",type=int,default=768)
    p.add_argument("--azimuth-step",type=int,default=45)
    p.add_argument("--up-axis",choices=("x","y","z","-x","-y","-z"),default="-y")
    p.add_argument("--max-views", type=int, default=3)
    p.add_argument("--min-pixels", type=int, default=256)
    p.add_argument("--min-fraction", type=float, default=0.05)
    args=p.parse_args()
    render(args.mesh,args.labels,args.out,args.size,args.azimuth_step,args.up_axis,
           args.max_views,args.min_pixels,args.min_fraction)

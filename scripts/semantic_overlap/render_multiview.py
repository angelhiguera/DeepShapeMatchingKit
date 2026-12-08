"""Standalone PartField multiview renderer: numpy, trimesh, vtk, pillow."""
import argparse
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
        draw.text((x+7,y+5), f"View {i:02d} | el={elev:g} az={azim:g}", fill="black")
    sheet.save(dest)


def render(mesh_path, label_path, out, size=768, step=45, up_axis="z"):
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
    camera.SetFocalPoint(*center)
    camera.SetParallelScale(radius*1.05)
    up = np.eye(3)["xyz".index(up_axis)]
    h1 = np.eye(3)[("xyz".index(up_axis)+1)%3]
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
            camera.SetPosition(*(center+3*radius*direction))
            camera.SetViewUp(*(h1 if abs(el)==90 else up))
            camera.OrthogonalizeViewUp()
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
                            "visible_pixels":visible.tolist()})
            print(f"View {i:02d}: {visible.sum()} foreground pixels",flush=True)
    finally:
        window.Finalize()
    matrix = np.stack(counts,axis=1)  # regions x cameras
    np.save(out/"visibility_counts.npy",matrix)
    fractions = matrix / matrix.sum(axis=0,keepdims=True)
    np.save(out/"visibility_fractions.npy",fractions)
    contact_sheet(paths,out/"contact_sheet.png")
    (out/"metadata.json").write_text(json.dumps({
        "mesh":str(mesh_path),"labels":str(label_path),"up_axis":up_axis,
        "size":size,"center":center.tolist(),"radius":float(radius),
        "regions":[{"region_id":i,"partfield_id":int(r),
                    "mask_value":i+1,"color_rgb":PALETTE[i].tolist(),
                    "faces":int((ids==i).sum())} for i,r in enumerate(original_ids)],
        "views":records,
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
    p.add_argument("--up-axis",choices=("x","y","z"),default="z")
    args=p.parse_args()
    render(args.mesh,args.labels,args.out,args.size,args.azimuth_step,args.up_axis)

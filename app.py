import io
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import trimesh

st.set_page_config(page_title="3D Model Viewer", layout="wide")

st.title("3D Model Viewer (STL/OBJ/PLY)")
uploaded = st.file_uploader("3Dファイルをアップロード", type=["stl", "obj", "ply"])

col1, col2, col3, col4 = st.columns(4)
with col1:
    sx = st.number_input("Scale X",  value=1.0, step=0.1)
with col2:
    sy = st.number_input("Scale Y",  value=1.0, step=0.1)
with col3:
    sz = st.number_input("Scale Z",  value=1.0, step=0.1)
with col4:
    rot_deg = st.slider("Rotate Z (deg)", min_value=0, max_value=359, value=0)

wire = st.checkbox("Wireframe", value=False)
show_axes = st.checkbox("Show axes", value=False)

if uploaded:
    mesh = trimesh.load(io.BytesIO(uploaded.read()), file_type=uploaded.name.split(".")[-1])
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())

    S = np.diag([sx, sy, sz, 1.0])
    Rz = trimesh.transformations.rotation_matrix(np.deg2rad(rot_deg), [0, 0, 1])
    T = Rz @ S
    mesh.apply_transform(T)

    v = mesh.vertices
    f = mesh.faces

    fig = go.Figure()
    fig.add_trace(go.Mesh3d(
        x=v[:,0], y=v[:,1], z=v[:,2],
        i=f[:,0], j=f[:,1], k=f[:,2],
        opacity=1.0,
        flatshading=True,
        name="mesh",
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.4, fresnel=0.1),
        lightposition=dict(x=1, y=1, z=2),
        showscale=False
    ))

    if wire:
        edges = mesh.edges_unique
        seg = np.column_stack((mesh.vertices[edges[:,0]], mesh.vertices[edges[:,1]]))
        xs, ys, zs = [], [], []
        for a, b in seg.reshape(-1, 2, 3):
            xs += [a[0], b[0], None]
            ys += [a[1], b[1], None]
            zs += [a[2], b[2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="wire"))

    if show_axes:
        axis_len = float(np.linalg.norm(mesh.extents)) if mesh.extents.any() else 1.0
        def axis_line(axis):
            vec = np.zeros(3); vec[axis] = axis_len
            return ([0, vec[0], None], [0, vec[1], None], [0, vec[2], None])
        for ax_name, ax_idx in zip(["X","Y","Z"], [0,1,2]):
            xs, ys, zs = axis_line(ax_idx)
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=f"axis-{ax_name}"))

    fig.update_layout(scene_aspectmode="data", margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Vertices: {len(v):,}  |  Faces: {len(f):,}")

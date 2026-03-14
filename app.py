import streamlit as st
import numpy as np
import trimesh
import plotly.graph_objects as go
import io
import itertools
from scipy.linalg import null_space
from scipy.spatial import ConvexHull

st.set_page_config(layout="wide", page_title="多维几何体截面探索器")
st.title("🌌 多维几何体截面探索器")

# 创建顶部标签页
tab1, tab2 = st.tabs(["🔪 第三维度：3D 切割 2D", "🧊 第四维度：4D 切割 3D"])

# ==========================================
#                  TAB 1: 3D
# ==========================================
with tab1:
    col_control, col_view = st.columns([1, 3])
    
    with col_control:
        st.header("3D 控制台")
        nx3 = st.slider("法向量 X", -1.0, 1.0, 0.5, 0.1, key="3d_nx")
        ny3 = st.slider("法向量 Y", -1.0, 1.0, 0.5, 0.1, key="3d_ny")
        nz3 = st.slider("法向量 Z", -1.0, 1.0, 0.5, 0.1, key="3d_nz")
        offset3 = st.slider("平面平移", -3.0, 3.0, 0.0, 0.1, key="3d_off")
        
        normal3 = np.array([nx3, ny3, nz3])
        if np.linalg.norm(normal3) == 0: normal3 = np.array([0, 1, 0])
        else: normal3 = normal3 / np.linalg.norm(normal3)
        plane_origin3 = normal3 * offset3

        uploaded_file = st.file_uploader("上传 3D 模型 (STL/OBJ)", type=["stl", "obj"])

    @st.cache_data
    def process_mesh(file_bytes, ext):
        mesh = trimesh.load(io.BytesIO(file_bytes), file_type=ext)
        if isinstance(mesh, trimesh.Scene):
            if len(mesh.geometry) == 0: return None
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        mesh.apply_translation(-mesh.centroid) 
        scale = 4.0 / np.max(mesh.extents) 
        mesh.apply_transform(trimesh.transformations.scale_matrix(scale))
        return mesh

    mesh = None
    if uploaded_file:
        ext = uploaded_file.name.split('.')[-1].lower()
        mesh = process_mesh(uploaded_file.getvalue(), ext)
    else:
        box = trimesh.creation.box(extents=[2, 2, 2])
        cylinder = trimesh.creation.cylinder(radius=0.6, height=4)
        mesh = box.difference(cylinder)

    if mesh:
        cross_section = mesh.section(plane_origin=plane_origin3, plane_normal=normal3)
        v_col1, v_col2 = col_view.columns(2)
        
        with v_col1:
            st.subheader("3D 视图：模型与切割面")
            fig3d = go.Figure(data=[go.Mesh3d(
                x=mesh.vertices[:,0], y=mesh.vertices[:,1], z=mesh.vertices[:,2],
                i=mesh.faces[:,0], j=mesh.faces[:,1], k=mesh.faces[:,2],
                opacity=0.2, color='lightblue', flatshading=True, name="3D 模型"
            )])
            
            # 渲染半透明切割平面
            plane_size = 4
            up = np.array([0, 0, 1]) if abs(normal3[2]) < 0.9 else np.array([1, 0, 0])
            v1 = np.cross(normal3, up)
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.cross(normal3, v1)
            corners = np.array([
                plane_origin3 + plane_size * v1 + plane_size * v2,
                plane_origin3 - plane_size * v1 + plane_size * v2,
                plane_origin3 - plane_size * v1 - plane_size * v2,
                plane_origin3 + plane_size * v1 - plane_size * v2
            ])
            fig3d.add_trace(go.Mesh3d(
                x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
                i=[0, 0], j=[1, 2], k=[2, 3],
                opacity=0.4, color='orange', flatshading=True, name="切割平面"
            ))

            # 渲染红色截面轮廓线
            if cross_section is not None:
                for entity in cross_section.entities:
                    discrete = entity.discrete(cross_section.vertices)
                    fig3d.add_trace(go.Scatter3d(
                        x=discrete[:, 0], y=discrete[:, 1], z=discrete[:, 2],
                        mode='lines', line=dict(color='red', width=6), name="相交轮廓"
                    ))

            fig3d.update_layout(scene=dict(xaxis=dict(range=[-4,4]), yaxis=dict(range=[-4,4]), zaxis=dict(range=[-4,4]), aspectmode='cube'), margin=dict(l=0,r=0,b=0,t=0), showlegend=False)
            st.plotly_chart(fig3d, use_container_width=True)

        with v_col2:
            st.subheader("2D 视图：截面轮廓")
            fig2d = go.Figure()
            if cross_section:
                slice_2d, _ = cross_section.to_planar()
                for entity in slice_2d.entities:
                    discrete = entity.discrete(slice_2d.vertices)
                    fig2d.add_trace(go.Scatter(x=discrete[:,0], y=discrete[:,1], mode='lines', fill='toself', line_color='red'))
            fig2d.update_layout(xaxis=dict(range=[-4,4]), yaxis=dict(range=[-4,4], scaleanchor="x", scaleratio=1), margin=dict(l=0,r=0,b=0,t=0), showlegend=False)
            st.plotly_chart(fig2d, use_container_width=True)


# ==========================================
#                  TAB 2: 4D
# ==========================================
with tab2:
    col_control4, col_view4 = st.columns([1, 3])
    
    with col_control4:
        st.header("4D 控制台")
        st.markdown("**1. 旋转超立方体 (4D空间)**")
        theta_xw = st.slider("XW 平面旋转", 0.0, 6.28, 0.0, 0.1)
        theta_zw = st.slider("ZW 平面旋转", 0.0, 6.28, 0.0, 0.1)
        
        st.markdown("**2. 定义切割超平面**")
        A = st.slider("X 轴分量 (A)", -1.0, 1.0, 1.0, 0.1)
        B = st.slider("Y 轴分量 (B)", -1.0, 1.0, 1.0, 0.1)
        C = st.slider("Z 轴分量 (C)", -1.0, 1.0, 1.0, 0.1)
        D = st.slider("W 轴分量 (D)", -1.0, 1.0, 1.0, 0.1)
        E = st.slider("超平面平移", -2.0, 2.0, 0.0, 0.1)
        
    with col_view4:
        v4_col1, v4_col2 = st.columns(2)
        
        # 1. 基础超立方体顶点 (16个)
        base_verts = np.array(list(itertools.product([-1, 1], repeat=4))).astype(float)
        
        # 2. 执行 4D 旋转矩阵计算
        cos_xw, sin_xw = np.cos(theta_xw), np.sin(theta_xw)
        cos_zw, sin_zw = np.cos(theta_zw), np.sin(theta_zw)
        verts_4d = np.zeros_like(base_verts)
        
        for i, (x, y, z, w) in enumerate(base_verts):
            # XW 旋转
            x_new = x * cos_xw - w * sin_xw
            w_new = x * sin_xw + w * cos_xw
            x, w = x_new, w_new
            # ZW 旋转
            z_new = z * cos_zw - w * sin_zw
            w_new = z * sin_zw + w * cos_zw
            z, w = z_new, w_new
            verts_4d[i] = [x, y, z, w]

        # 生成 32 条边
        edges_4d = []
        for i in range(16):
            for j in range(i + 1, 16):
                if np.sum(np.abs(base_verts[i] - base_verts[j])) == 2:
                    edges_4d.append((i, j))
        
        # 3. 计算超平面交点并标记被切到的边
        normal4 = np.array([A, B, C, D])
        if np.linalg.norm(normal4) == 0: normal4 = np.array([0,0,0,1])
        normal4 = normal4 / np.linalg.norm(normal4)
        
        intersect_pts = []
        cut_edges = [] # 记录被切断的边
        
        for e in edges_4d:
            p1, p2 = verts_4d[e[0]], verts_4d[e[1]]
            v1 = np.dot(normal4, p1) - E
            v2 = np.dot(normal4, p2) - E
            
            if v1 * v2 <= 0:
                cut_edges.append(e)
                if v1 == v2: 
                    intersect_pts.append(p1)
                else:
                    t = v1 / (v1 - v2)
                    pt = p1 + t * (p2 - p1)
                    intersect_pts.append(pt)

        # ----------------------------------------------------
        # 渲染左侧：3D 截面图
        # ----------------------------------------------------
        with v4_col1:
            st.subheader("🔪 提取出的 3D 截面")
            if len(intersect_pts) < 4:
                st.warning("未切到体积。请尝试移动平面或旋转物体。")
            else:
                unique_pts = np.unique(np.array(intersect_pts).round(5), axis=0)
                basis_3d = null_space(normal4.reshape(1, 4))
                shifted_pts = unique_pts - (normal4 * E)
                pts_3d = np.dot(shifted_pts, basis_3d)
                
                try:
                    hull = ConvexHull(pts_3d)
                    fig4d_slice = go.Figure(data=[
                        go.Mesh3d(
                            x=pts_3d[:,0], y=pts_3d[:,1], z=pts_3d[:,2],
                            i=hull.simplices[:,0], j=hull.simplices[:,1], k=hull.simplices[:,2],
                            opacity=0.8, color='crimson', flatshading=True
                        ),
                        go.Scatter3d(
                            x=pts_3d[:,0], y=pts_3d[:,1], z=pts_3d[:,2],
                            mode='markers', marker=dict(size=4, color='black')
                        )
                    ])
                    fig4d_slice.update_layout(scene=dict(xaxis=dict(range=[-2.5, 2.5]), yaxis=dict(range=[-2.5, 2.5]), zaxis=dict(range=[-2.5, 2.5]), aspectmode='cube'), margin=dict(l=0, r=0, b=0, t=0))
                    st.plotly_chart(fig4d_slice, use_container_width=True)
                except Exception:
                    st.info("切面扁平，调整角度即可。")

        # ----------------------------------------------------
        # 渲染右侧：完整的 4D 透视投影图 (加入高亮切割绿点！)
        # ----------------------------------------------------
        with v4_col2:
            st.subheader("🧊 超立方体 3D 投影")
            
            # 4D 到 3D 透视投影计算
            cam_w = 3.0 # 设置一个 4D 摄像机距离
            projected_verts = []
            for v in verts_4d:
                w_dist = cam_w - v[3]
                factor = 2.0 / w_dist if w_dist != 0 else 1.0 # 透视缩定因子
                projected_verts.append([v[0]*factor, v[1]*factor, v[2]*factor])
            projected_verts = np.array(projected_verts)

            # 把计算出的 4D 交点也用同样的透视算法投影到 3D 视图里
            projected_intersects = []
            for v in intersect_pts:
                w_dist = cam_w - v[3]
                factor = 2.0 / w_dist if w_dist != 0 else 1.0
                projected_intersects.append([v[0]*factor, v[1]*factor, v[2]*factor])
            if len(projected_intersects) > 0:
                projected_intersects = np.array(projected_intersects)

            # 拆分正常边和被切到的边
            edge_x_uncut, edge_y_uncut, edge_z_uncut = [], [], []
            edge_x_cut, edge_y_cut, edge_z_cut = [], [], []

            for e in edges_4d:
                p1, p2 = projected_verts[e[0]], projected_verts[e[1]]
                if e in cut_edges:
                    edge_x_cut.extend([p1[0], p2[0], None])
                    edge_y_cut.extend([p1[1], p2[1], None])
                    edge_z_cut.extend([p1[2], p2[2], None])
                else:
                    edge_x_uncut.extend([p1[0], p2[0], None])
                    edge_y_uncut.extend([p1[1], p2[1], None])
                    edge_z_uncut.extend([p1[2], p2[2], None])

            fig_tess = go.Figure()
            # 1. 绘制没被切到的边 (淡蓝色)
            fig_tess.add_trace(go.Scatter3d(
                x=edge_x_uncut, y=edge_y_uncut, z=edge_z_uncut,
                mode='lines', line=dict(color='rgba(100, 200, 255, 0.4)', width=3), name="未切割部分"
            ))
            # 2. 绘制被切面穿过的边 (红色高亮)
            fig_tess.add_trace(go.Scatter3d(
                x=edge_x_cut, y=edge_y_cut, z=edge_z_cut,
                mode='lines', line=dict(color='red', width=6), name="被切平面"
            ))
            # 3. 绘制超立方体的基础顶点 (白底蓝边)
            fig_tess.add_trace(go.Scatter3d(
                x=projected_verts[:,0], y=projected_verts[:,1], z=projected_verts[:,2],
                mode='markers', marker=dict(color='white', size=4, line=dict(color='blue', width=1)), showlegend=False
            ))
            # 4. 绘制切割交点 (荧光绿)
            if len(projected_intersects) > 0:
                fig_tess.add_trace(go.Scatter3d(
                    x=projected_intersects[:,0], y=projected_intersects[:,1], z=projected_intersects[:,2],
                    mode='markers', marker=dict(color='green', size=3, symbol='diamond'), name="切割交点"
                ))
            
            fig_tess.update_layout(scene=dict(xaxis=dict(range=[-2.5, 2.5]), yaxis=dict(range=[-2.5, 2.5]), zaxis=dict(range=[-2.5, 2.5]), aspectmode='cube'), margin=dict(l=0, r=0, b=0, t=0), showlegend=False)
            st.plotly_chart(fig_tess, use_container_width=True)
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

# ==========================================
# 核心工厂：生成不同四维正多胞体的顶点和边
# ==========================================
@st.cache_data
def get_4d_shape(shape_name):
    if shape_name == "超立方体 (8-Cell)":
        verts = np.array(list(itertools.product([-1, 1], repeat=4))).astype(float)
        edges = []
        for i in range(16):
            for j in range(i + 1, 16):
                # 曼哈顿距离为 2 的顶点相连
                if np.sum(np.abs(verts[i] - verts[j])) == 2:
                    edges.append((i, j))
        return verts, edges

    elif shape_name == "正十六胞体 (16-Cell)":
        # 8个顶点：(±1.5,0,0,0) 的所有排列
        verts = []
        for i in range(4):
            v1, v2 = [0]*4, [0]*4
            v1[i], v2[i] = 1.5, -1.5
            verts.extend([v1, v2])
        verts = np.array(verts).astype(float)
        edges = []
        for i in range(8):
            for j in range(i + 1, 8):
                # 除了距离为 3 (正对面) 的点不连，其他全连 (距离为 √4.5 ≈ 2.12)
                if np.linalg.norm(verts[i] - verts[j]) < 2.9:
                    edges.append((i, j))
        return verts, edges

    elif shape_name == "正二十四胞体 (24-Cell)":
        # 24个顶点：(±1.2, ±1.2, 0, 0) 的所有排列
        verts_set = set()
        for pos in itertools.combinations(range(4), 2):
            for signs in itertools.product([-1.2, 1.2], repeat=2):
                v = [0.0, 0.0, 0.0, 0.0]
                v[pos[0]], v[pos[1]] = signs[0], signs[1]
                verts_set.add(tuple(v))
        verts = np.array(list(verts_set))
        edges = []
        for i in range(24):
            for j in range(i + 1, 24):
                # 连线距离为 1.2 * √2 ≈ 1.697
                if np.isclose(np.linalg.norm(verts[i] - verts[j]), 1.2 * np.sqrt(2), atol=0.05):
                    edges.append((i, j))
        return verts, edges

    elif shape_name == "正五胞体 (5-Cell)":
        # 5个顶点：4个构成三维正四面体，第5个在W轴延伸
        r = 1.2
        verts = np.array([
            [r, r, r, -r/np.sqrt(5)],
            [r, -r, -r, -r/np.sqrt(5)],
            [-r, r, -r, -r/np.sqrt(5)],
            [-r, -r, r, -r/np.sqrt(5)],
            [0, 0, 0, r * 4/np.sqrt(5)]
        ])
        verts = verts - np.mean(verts, axis=0) # 将质心移到原点
        edges = list(itertools.combinations(range(5), 2)) # 所有点互相连接
        return verts, edges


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
        
        # --- 新增：四维多胞体选择器 ---
        st.markdown("**1. 选择四维几何体**")
        shape_choice = st.selectbox(
            "探索不同的高维宇宙结构：", 
            ["超立方体 (8-Cell)", "正十六胞体 (16-Cell)", "正二十四胞体 (24-Cell)", "正五胞体 (5-Cell)"]
        )
        
        st.markdown("**2. 旋转几何体 (4D空间)**")
        theta_xw = st.slider("XW 平面旋转", 0.0, 6.28, 0.0, 0.1)
        theta_zw = st.slider("ZW 平面旋转", 0.0, 6.28, 0.0, 0.1)
        
        st.markdown("**3. 定义切割超平面**")
        A = st.slider("X 轴分量 (A)", -1.0, 1.0, 1.0, 0.1)
        B = st.slider("Y 轴分量 (B)", -1.0, 1.0, 1.0, 0.1)
        C = st.slider("Z 轴分量 (C)", -1.0, 1.0, 1.0, 0.1)
        D = st.slider("W 轴分量 (D)", -1.0, 1.0, 1.0, 0.1)
        E = st.slider("超平面平移", -2.0, 2.0, 0.0, 0.1)
        
    with col_view4:
        v4_col1, v4_col2 = st.columns(2)
        
        # 1. 获取选定多胞体的基础顶点和边
        base_verts, edges_4d = get_4d_shape(shape_choice)
        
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

        # 3. 计算超平面交点并标记被切到的边
        normal4 = np.array([A, B, C, D])
        if np.linalg.norm(normal4) == 0: normal4 = np.array([0,0,0,1])
        normal4 = normal4 / np.linalg.norm(normal4)
        
        intersect_pts = []
        cut_edges = [] 
        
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
                st.warning("当前超平面未切到体积，请尝试移动平面。")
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
                    st.info("切面扁平（例如切到了表面），调整角度即可。")

        # ----------------------------------------------------
        # 渲染右侧：完整的 4D 透视投影图
        # ----------------------------------------------------
        with v4_col2:
            st.subheader(f"🧊 {shape_choice.split(' ')[0]} 3D 投影")
            
            # 4D 到 3D 透视投影计算
            cam_w = 3.0 
            projected_verts = []
            for v in verts_4d:
                w_dist = cam_w - v[3]
                factor = 2.0 / w_dist if w_dist != 0 else 1.0 
                projected_verts.append([v[0]*factor, v[1]*factor, v[2]*factor])
            projected_verts = np.array(projected_verts)

            # 投影交点
            projected_intersects = []
            for v in intersect_pts:
                w_dist = cam_w - v[3]
                factor = 2.0 / w_dist if w_dist != 0 else 1.0
                projected_intersects.append([v[0]*factor, v[1]*factor, v[2]*factor])
            if len(projected_intersects) > 0:
                projected_intersects = np.array(projected_intersects)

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
            # 未切割的边
            fig_tess.add_trace(go.Scatter3d(
                x=edge_x_uncut, y=edge_y_uncut, z=edge_z_uncut,
                mode='lines', line=dict(color='rgba(100, 200, 255, 0.4)', width=3), name="未切割部分"
            ))
            # 被切割穿透的边 (红线)
            fig_tess.add_trace(go.Scatter3d(
                x=edge_x_cut, y=edge_y_cut, z=edge_z_cut,
                mode='lines', line=dict(color='red', width=6), name="被切平面"
            ))
            # 顶点
            fig_tess.add_trace(go.Scatter3d(
                x=projected_verts[:,0], y=projected_verts[:,1], z=projected_verts[:,2],
                mode='markers', marker=dict(color='white', size=4, line=dict(color='blue', width=1)), showlegend=False
            ))
            # 切断点 (荧光绿)
            if len(projected_intersects) > 0:
                fig_tess.add_trace(go.Scatter3d(
                    x=projected_intersects[:,0], y=projected_intersects[:,1], z=projected_intersects[:,2],
                    mode='markers', marker=dict(color='lime', size=8, symbol='diamond'), name="切割交点"
                ))
            
            fig_tess.update_layout(scene=dict(xaxis=dict(range=[-3, 3]), yaxis=dict(range=[-3, 3]), zaxis=dict(range=[-3, 3]), aspectmode='cube'), margin=dict(l=0, r=0, b=0, t=0), showlegend=False)
            st.plotly_chart(fig_tess, use_container_width=True)
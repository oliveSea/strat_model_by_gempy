"""
(c) 2025 by Filippe Ferreira, licensed under CC-BY 4.0

Build model
"""
import gempy as gp
from f0_prepare_data import *
from gempy_engine.core.data.stack_relation_type import StackRelationType
import gempy_viewer as gpv
import numpy as np
# PARAMETERS
# What to do
plot_2d = False
plot_3d = False
export_model = True
out_model_dir = os.path.abspath("out")


if __name__ == "__main__":
        
    # Get topograpy as XYZ matrix
    topo_xyz_df = pd.read_csv(topo_xyz_path, sep=' ',names=['X', 'Y', 'Z'])
    # Get stratigraphic data
    model_dc_sp_df = pd.read_csv(model_dc_sp_path, sep=',')

    # model_extent = [min(model_dc_sp_df['X']), max(model_dc_sp_df['X']),
    #                 min(model_dc_sp_df['Y']), max(model_dc_sp_df['Y']),
    #                 min([model_dc_sp_df['Z'].min(),topo_xyz_df["Z"].min()]), max([model_dc_sp_df['Z'].max(),topo_xyz_df["Z"].max()])]
    model_extent = [model_bbox[0], model_bbox[2], 
                    model_bbox[1], model_bbox[3], 
                    min([model_dc_sp_df['Z'].min(),topo_xyz_df["Z"].min()]), max([model_dc_sp_df['Z'].max(),topo_xyz_df["Z"].max()])]
    unique_formations = tuple(model_dc_sp_df['formation'].unique())

    # Create a GeoModel instance
    geo_model = gp.create_geomodel(
        project_name=model_name,
        extent = model_extent,
        # refinement=6,
        resolution=[50, 50, 50],
        importer_helper=gp.data.ImporterHelper(
            path_to_orientations=model_dc_ori_path,
            path_to_surface_points=model_dc_sp_path
        )
    )


    #Set section grid
    # mid_x = (model_extent[0] + model_extent[1]) / 2
    # mid_y = (model_extent[2] + model_extent[3]) / 2
    # mid_z = (model_extent[4] + model_extent[5]) / 2
    # gp.set_section_grid(
    #     grid=geo_model.grid,
    #     section_dict={
    #         'section1': ([model_extent[0], model_extent[1]], [mid_y, mid_y], [0,1000]),
    #         'section2': ([mid_x, mid_x], [model_extent[2], model_extent[3]], [50,50]),
    #     }  # p1,p2,resolution
    # )

    # Set topography
    gp.set_topography_from_arrays(geo_model.grid,np.array(topo_xyz_df[['X', 'Y', 'Z']]))
    # geo_model.interpolation_options.number_octree_levels_surface = 5

    # Map geological series to surfaces
    gp.map_stack_to_surfaces(
        gempy_model=geo_model,
        mapping_object={
            "Strat_Series": unique_formations,
        }
    )
    # Define the structural relation
    # geo_model.structural_frame.structural_groups[0].structural_relation = StackRelationType.ONLAP
    # geo_model.interpolation_options.mesh_extraction = False

    # Compute the geological model
    gp.compute_model(geo_model)
    if plot_2d:
        ##PLOT2D
        # p = gpv.plot_2d(geo_model, section_names=['section1'], show_boundaries=False, ve=5)
        gpv.plot_2d(geo_model,direction=["x"],show_topography=True,ve=2.5,show_data= False)
        gpv.plot_2d(geo_model,direction=["y"],show_topography=True, ve=2.5,show_data= False)

    # gpv.plot_2d(geo_model, show=True, show_data=True, show_boundaries=False)
    # gpv.plot_2d(geo_model, show_topography=True, section_names=['topography'], plotter_type='background', show_data=True, show_lith=True, show_boundaries=False)
    print("")

    if plot_3d:
        ##PLOT3D
        gpv.plot_3d(geo_model, show_lith=True, show_boundaries=False, show_topography=True, ve=2.5,  
                    kwargs_plot_structured_grid={'opacity': .9},
                    kwargs_lithology={'alpha': 0.1 },
                    kwargs_pyvista_bounds={
                    'show_xlabels':False,
                    'show_ylabels':False,
                    'show_zlabels':False,
                    "show_xaxis":False,
                    "show_yaxis":False,
                    "show_zaxis":False,
            },)

if export_model:
    """ Export model
    1) to blender:
        set origin to 0,0,0
        - get faces and vertices
        geo_model.solutions.dc_meshes[0].vertices
        geo_model.solutions.dc_meshes[0].edges
        Note that the xyz coordinates of the vertices will be in a transformed state. To get the real coordinates use:
    geo_model.input_transform.apply_inverse(geo_model.solutions.dc_meshes[0].vertices)

    The coordinates of your grid are stored in:
    geo_model.grid.regular_grid.values

    And the corresponding lithology ID values are in:
    geo_model.solutions.raw_arrays.lith_block
    """
    os.makedirs(out_model_dir, exist_ok=True)
    # p3 = gpv.plot_3d(geo_model, vex=2.5, show=False)
    # p3.p.export_obj(os.path.join(out_model_dir, f"{model_name}.obj"))
    # print(f"Model exported to {out_model_dir}")

    # enter values to shift model so origin is close to 0,0,0
    x0, y0, z0 = model_extent[0],model_extent[2],model_extent[4] #int(model_extent[0]/1E3)*1E3, int(model_extent[2]/1E3)*1E3, int(model_extent[4])
    ori_shift = np.array([x0, y0, z0])
    # all_verts = geo_model.solutions.raw_arrays.vertices
    # all_faces = geo_model.solutions.raw_arrays.edges
    vert_edges_dict = {
        unique_formations[ii]: {
            "verts": geo_model.input_transform.apply_inverse(geo_model.solutions.dc_meshes[ii].vertices) - ori_shift,
            "edges": geo_model.solutions.dc_meshes[ii].edges,   #all_faces[ii] #geo_model.solutions.dc_meshes[ii].edges,
        }
        for ii in range(len(unique_formations))
    }

    # save model
    # one array per surface
    for ii,form_n in enumerate(vert_edges_dict.keys()):
        out_obj_path = os.path.join(out_model_dir,f'S{ii:03d}_{form_n}.obj')
        with open(out_obj_path, 'w') as f:
            vert_str = [f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n" for v in vert_edges_dict[form_n]["verts"]] # vertices
            faces_str = [f"f {1+f[0]} {1+f[1]} {1+f[2]}\n" for f in vert_edges_dict[form_n]["edges"]]    # faces
            f.writelines(vert_str)
            f.writelines(faces_str)
            # np.save(f'vertices/vert_{i:06d}.npy' %i, vert_inv[i]-[x0, y0, z0])
            # np.save('faces/' + 'faces_{i:06d}.npy' %i, faces[i])
    print(f"Model exported to {out_model_dir}")
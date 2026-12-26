"""Write media/README.md, one preview per benchmark. Run by bloss.py media."""
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = "dambreak_martin1952 grain_column crack_holes glass_wavy_crack plate_eddy_team7 crease_soft_block paste_box chladni_plate self_heating organ_pipe perfect_egg spaghetti capillary_wave honey_spreading steel_team13 flipping_handle taylor_couette sinking_sphere ketchup_bostwick bridge_snaps falling_slinky yoshimura_core dented_ball swirl_decay soap_film silo_mankoc2007 lid_cavity squeeze_flow peristalsis stretched_sheet microwave_food drop_electric_field convection_magnetic flag_heat wave_bar mhd_duct ringing_beam benard_marangoni piezo_bimorph cylinder_3d duct_flow bubble_bhaga1981 impact_wilkins1973 bubble_raft rubber_balloon fatigue_virkler1979 drying_banana crack_kalthoff2000 blast_sedov foam_rising_yazhgur2016 step_driver1985 flag_flapping melting_wax cylinder_vortices channel_moser1999 soft_contact_friction crack_injected crack_porous crack_wet_gel reaction_front thread_anna2001 bree_ratchet rubber_rivlin porous_mandel drying_slice radiation_fin magnet_wire contact_hertz creep_tube viscoelastic_cylinder foam_drainage eddy_current_bar strip_elastica sloshing_tank copper_bar_impact crack_centre plate_vibration_buckling roof_scordelis bubble_hysing2009 beam_bending convection_cavity pores_sangani1982 paste_pipe sound_cylinder flag_steady cavity_resonance coupled_heat tube_plastic_thermal".split()
REMARK = dict(eddy_current_bar=" The video shows a coil and bar without a reference; the check against the exact solution uses a simpler case.", flag_steady=" The bending is drawn 20 times larger.")


def gallery():                                              # media/README.md, one preview per benchmark
    import glob, yaml
    has = lambda c: glob.glob(f"{R}/benchmarks/{c}/media/*.png"); C = [c for c in sorted(os.listdir(R+"/benchmarks"), key=lambda c: ORDER.index(c) if c in ORDER else 99) if has(c)]; g = ["# Gallery", "", "One picture or video per benchmark, drawn from the simulation results by `media/draw.py`. Click a preview for the video. Where an experiment or an exact solution exists, it is drawn on top where possible.", "", "<table>"]
    def cell(c):
        y = yaml.safe_load(open(f"{R}/benchmarks/{c}/case.yaml")); f = os.path.relpath(has(c)[0], R)[:-4]; v = os.path.exists(f"{R}/{f}.mp4"); return f'<td width="50%" valign="top"><a href="../{f}.{"mp4" if v else "png"}"><img src="../{f}.{"gif" if v else "png"}" width="100%" alt="{y["title"]}"></a><br><b>{y["title"]}</b> ({y["compared_with"]}).{REMARK.get(c, "")}</td>'
    for i in range(0, len(C), 2): g.append("<tr>"+"".join(cell(c) for c in C[i:i+2])+"</tr>")
    open(R+"/media/README.md", "w").write("\n".join(g+["</table>"])+"\n")


gallery()

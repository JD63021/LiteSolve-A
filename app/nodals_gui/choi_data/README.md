# Choi references

- `developed.csv` contains the three velocity components on the original 169-node square inlet, in the ordering of `inlet_profile_developed_200k_matched.csv` from the earlier Choi BF3 package. The y and z coordinates are in m and velocity in m/s.
- `inlet_tri.csv` contains the zero-based triangles of the corresponding inlet from `mirror.npz`, mapped with its original profile indices.
- `choi.csv` contains the original 70 Choi markers from `choi_experimental_digitized_from_azore.csv`. They were read from figures 4–8 of the [Azore 180° U-bend case study](https://www.azorecfd.com/resources/flow-through-180-degree-u-bend).
- `azore.csv` uses only the Azore CFD column and corresponding angles and positions in the earlier `ubend_four_way_digitized_curves.csv`. That table used calibrated colour traces from the same figures and interpolation across short occlusions. Unavailable endpoints are omitted. The report keeps the original experimental markers separate.

The two reference tables are approximate digitizations. Distance increases from the inner wall to the outer wall in mm. All speeds are streamwise in m/s. Each figure spans the centre of the duct at z = 0.

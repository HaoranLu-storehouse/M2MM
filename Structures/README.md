# Ground-state structure pairs

Each m{m}n{m-1} directory contains the DPMD benchmark (`DPMD_POSCAR.vasp`) and the final ReMoField prediction (`ReMoField_POSCAR.vasp`), for all 13 cases m = 7–19. These are ground-state structures; the production model uses p = 4 and G = 1 for the photoresponse.

Files are standard VASP POSCAR format: lattice vectors in angstroms, species ordered Cr then I, and Direct fractional coordinates. Both members of a pair share the cell, atom counts and species order. In-plane fractional coordinates are wrapped into the periodic cell; coordinates and lattice vectors are copied unchanged from the final production outputs. `structure_index.csv` records m, n, twist angle, atom counts, paths and checksums.

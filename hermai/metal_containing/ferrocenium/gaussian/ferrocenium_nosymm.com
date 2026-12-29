%nproc=24
%mem=24GB
%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/metal_containing/ferrocenium/spin_opt/doublet/ferrocenium_doublet_reopt.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/metal_containing/ferrocenium/nosymm_gs/ferrocenium_nosymm.chk

# b3pw91/def2svp nosymm pop=nbo7read guess=read geom=checkpoint scf=(maxcycle=500,xqc)

NBO7 single point, ferrocenium doublet, stable wavefunction and re-optimised geometry

1 2

 $NBO NAOMO $END


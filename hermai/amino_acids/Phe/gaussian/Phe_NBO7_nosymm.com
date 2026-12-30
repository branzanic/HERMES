%nproc=8
%mem=50GB
%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/Phe/gaussNBO7/Phe_opt.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/Phe/gaussNBO7/nosymm/Phe_NBO7_nosymm.chk
# b3pw91/def2svp pop=nbo7read guess=read geom=checkpoint nosymm scf=maxcycle=500

Phe NBO7 single point - nosymm

0 1

 $NBO NAOMO $END


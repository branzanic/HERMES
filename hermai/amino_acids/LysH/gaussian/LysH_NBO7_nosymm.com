%nproc=8
%mem=50GB
%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/LysH/gaussNBO7/LysH_opt.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/LysH/gaussNBO7/nosymm/LysH_NBO7_nosymm.chk
# b3pw91/def2svp pop=nbo7read guess=read geom=checkpoint nosymm scf=maxcycle=500

LysH NBO7 single point - nosymm

0 1

 $NBO NAOMO $END


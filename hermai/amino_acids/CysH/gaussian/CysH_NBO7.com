%nproc=8
%mem=50GB
%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/CysH/gaussNBO7/CysH_opt.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/CysH/gaussNBO7/CysH_NBO7.chk
# b3pw91/def2svp pop=nbo7read guess=read geom=checkpoint scf=maxcycle=500

CysH NBO7 single point

0 1

 $NBO NAOMO $END


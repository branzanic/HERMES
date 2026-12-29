%nproc=8
%mem=50GB
%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/Asp-/gaussNBO7/Asp-_opt.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/amino_acids/Asp-/gaussNBO7/Asp-_NBO7.chk
# b3pw91/def2svp pop=nbo7read guess=read geom=checkpoint scf=maxcycle=500

Asp- NBO7 single point

-1 1

 $NBO NAOMO $END


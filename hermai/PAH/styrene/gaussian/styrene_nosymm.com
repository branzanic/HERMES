%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/styrene/gaussNBO7/styrene_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/styrene/gaussNBO7/nosymm_gs/styrene_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), styrene

0 1
 C                0        0.46581250     -0.21525000      0.00000000
 C                0       -0.23218750      0.99375000      0.00000000
 C                0       -1.62818750      0.99375000      0.00000000
 C                0       -2.32618750     -0.21525000      0.00000000
 C                0       -1.62818750     -1.42425000      0.00000000
 C                0       -0.23218750     -1.42425000      0.00000000
 C                0        1.92781250     -0.21525000      0.00000000
 C                0        2.59081250      0.93275000      0.00000000
 H                0        0.30881250      1.93075000      0.00000000
 H                0       -2.16918750      1.93075000      0.00000000
 H                0       -3.40818750     -0.21525000      0.00000000
 H                0       -2.16918750     -2.36125000      0.00000000
 H                0        0.30881250     -2.36125000      0.00000000
 H                0        2.46881250     -1.15225000      0.00000000
 H                0        2.04981250      1.86975000      0.00000000
 H                0        3.67281250      0.93275000      0.00000000

 $NBO NAOMO $END


%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/naphthalene/gaussNBO7/naphthalene_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/naphthalene/gaussNBO7/nosymm_gs/naphthalene_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), naphthalene

0 1
 H                0        2.29072935      2.75318122     -0.00011912
 C                0       -1.74982369      0.60671898     -0.00014493
 H                0       -2.28958520      1.54185076     -0.00042287
 C                0       -2.44986351     -0.60533635      0.00020029
 H                0       -3.53002133     -0.60524925      0.00046879
 C                0       -1.75053483     -1.81872392      0.00029922
 H                0       -2.29074345     -2.75305642     -0.00036165
 C                0       -0.35028868     -1.81833064     -0.00044936
 H                0        0.18903400     -2.75432517      0.00007972
 C                0        0.35000227     -0.60612471      0.00016159
 C                0       -0.34976523      0.60640010      0.00031380
 H                0       -0.18948693      2.75358721     -0.00030935
 C                0        0.35027458      1.81845543     -0.00003142
 C                0        1.75033304      1.81813655      0.00042732
 H                0        3.53025837      0.60552463      0.00000661
 C                0        2.45010055      0.60561174      0.00027510
 H                0        2.28957110     -1.54172596     -0.00005791
 C                0        1.74980959     -0.60659419     -0.00033584

 $NBO NAOMO $END


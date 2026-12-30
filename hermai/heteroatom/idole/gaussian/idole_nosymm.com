%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/heteroatom/idole/gaussNBO7/idole_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/heteroatom/idole/gaussNBO7/nosymm_gs/idole_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), idole

0 1
 H               0     -3.07605200     -1.27373600     -0.00000000
 N               0      1.56450400     -1.07776400     -0.00005400
 C               0      2.38576600      0.02587200      0.00004900
 C               0      1.62490000      1.16825100     -0.00002200
 C               0      0.25061200      0.75271400      0.00001000
 C               0      0.25180600     -0.67153700      0.00001200
 C               0     -0.98323100      1.42928500     -0.00000200
 C               0     -2.15893700      0.69050500      0.00000200
 C               0     -2.13375600     -0.71969200      0.00000700
 C               0     -0.93274700     -1.41874200      0.00000700
 H               0      1.87794100     -2.03780600     -0.00001300
 H               0      3.46856400     -0.08896200      0.00009800
 H               0      2.00395600      2.18809800     -0.00006900
 H               0     -1.01299700      2.52207100     -0.00000900
 H               0     -3.12251600      1.20647800     -0.00000800
 H               0     -0.91690900     -2.51172700     -0.00000400

 $NBO NAOMO $END


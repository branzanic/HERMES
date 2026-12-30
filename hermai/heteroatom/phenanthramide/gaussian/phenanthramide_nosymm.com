%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/heteroatom/phenanthramide/gaussNBO7/phenanthramide_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/heteroatom/phenanthramide/gaussNBO7/nosymm_gs/phenanthramide_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), phenanthramide

0 1
 H               0      4.64372700     -0.19679300      0.00001600
 C               0     -1.51322900     -1.56717900      0.00000000
 C               0     -2.89509000     -1.49568800      0.00001800
 C               0     -3.54299000     -0.24568500      0.00000900
 C               0     -2.79498900      0.91559500     -0.00002000
 C               0     -1.38220200      0.86718300      0.00000600
 C               0     -0.72202600     -0.39658300      0.00000300
 N               0     -0.70755100      2.06590000     -0.00001500
 C               0      0.58776900      2.04679800      0.00001600
 C               0      1.39013600      0.85355600      0.00000300
 C               0      0.72837000     -0.40363800     -0.00001200
 C               0      2.80094700      0.91457000      0.00000500
 C               0      3.55209500     -0.24507900     -0.00000400
 C               0      2.90221600     -1.49480700      0.00000700
 C               0      1.52060700     -1.57406900     -0.00002400
 H               0     -1.03281000     -2.54750900      0.00000300
 H               0     -3.48511700     -2.41572600      0.00002500
 H               0     -4.63481400     -0.19629100      0.00000300
 H               0     -3.26080200      1.90322700     -0.00003600
 H               0      1.10523400      3.01720300      0.00003300
 H               0      3.28808700      1.89390300      0.00003200
 H               0      3.49517100     -2.41314600      0.00001100
 H               0      1.04449900     -2.55601600     -0.00002200

 $NBO NAOMO $END


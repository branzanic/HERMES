%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/benzene/gaussNBO7/benzene_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/benzene/gaussNBO7/nosymm_gs/benzene_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), benzene

0 1
 H               0      0.89861800      2.32229900      0.00011600
 C               0     -0.87593900      1.08745200     -0.00012500
 H               0     -1.56214900      1.93919700     -0.00022200
 C               0     -1.37971300     -0.21476400      0.00007200
 H               0     -2.46044800     -0.38321800      0.00003400
 C               0     -0.50380600     -1.30228900      0.00007500
 H               0     -0.89853800     -2.32233700      0.00006700
 C               0      0.87586300     -1.08745900     -0.00012600
 H               0      1.56211300     -1.93917500     -0.00021200
 C               0      1.37973000      0.21487800      0.00007800
 H               0      2.46053400      0.38284800      0.00000700
 C               0      0.50384400      1.30224600      0.00006200

 $NBO NAOMO $END


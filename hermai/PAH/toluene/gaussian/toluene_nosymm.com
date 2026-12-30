%oldchk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/toluene/gaussNBO7/toluene_NBO7.chk
%chk=/home/adrian/projects/eRoutes/molecules/_B3PW91/Benchmark/PAH/toluene/gaussNBO7/nosymm_gs/toluene_nosymm.chk
%nproc=1
%mem=2GB
# b3pw91/def2svp nosymm pop=nbo7read guess=read scf=(maxcycle=500,xqc)

NBO7 single point, nosymm (matched frame), toluene

0 1
 H                0        2.82338747     -0.59692769      0.00011207
 C                0       -0.35615413      0.61716173     -0.00019622
 C                0       -1.05663557     -0.59463844      0.00011371
 C                0       -0.35730992     -1.80741815      0.00003645
 C                0        1.04249717     -1.80839769     -0.00035074
 C                0        1.74322973     -0.59644700      0.00029551
 C                0        1.04390408      0.61633271      0.00037277
 C                0       -1.11981182      1.94273929      0.00006653
 H                0       -2.13679330     -0.59415775      0.00029715
 H                0       -0.89829806     -2.74241635     -0.00040055
 H                0        1.58191789     -2.74372607     -0.00001500
 H                0        1.58464110      1.55118040     -0.00014641
 H                0       -1.29825838      2.25182414      1.00854528
 H                0       -0.54114927      2.68833105     -0.50458046
 H                0       -2.05516701      1.81655981     -0.50415009

 $NBO NAOMO $END


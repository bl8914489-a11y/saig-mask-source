# Fig. S4: 108-cell aggregation sweep, mean AUROC over 3 sequences (data/figS4_sweep_means.dat from sweep108.csv).
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.3in,2.5in font FONT.',8' enhanced
set output 'out/supp/Fig_S4.pdf'
set palette defined (0 '#440154', 0.25 '#3B528B', 0.5 '#21908C', 0.75 '#5DC863', 1 '#FDE725')
set cbrange [0.3:0.96]
array AG[3]=['mean','max','top-5 mean']
Y(v)=0.2+0.68*(v-0.3)/0.66
set multiplot
set border 0; set tics scale 0
set xrange [-0.5:2.5]; set yrange [3.5:-0.5]
set xtics ('frame 0' 0, 'frame 6' 1, 'frame 12' 2) font FONT.',7'
set ytics ('L0' 0, 'L1' 1, 'L2' 2, 'L3' 3) font FONT.',7'
set label 1 'Reference frame' at screen 0.42,0.04 center font FONT.',8'
do for [a=0:2] {
  set origin a*0.27,0.08; set size 0.28,0.9
  set lmargin 5; set rmargin 0.5; set tmargin 2; set bmargin 2.4
  set title sprintf('head aggregation: %s', AG[a+1]) font FONT.',8'
  if (a==0) { set ylabel 'Layer' offset 1,0 } else { unset ylabel }
  if (a==2) {
    set colorbox user origin screen 0.86,0.2 size screen 0.022,0.68
    set cbtics 0.3,0.1,0.9 font FONT.',7' scale 0.5
    set cblabel 'AUROC (mean of 3 sequences)' font FONT.',7' offset -0.3,0
    set arrow 1 from screen 0.855,Y(0.914) to screen 0.887,Y(0.914) nohead lw 2.2 lc rgb '#000000' front
    set label 2 'prior 0.914' at screen 0.95,Y(0.914)+0.06 center font FONT.',7' front
  } else { unset colorbox }
  plot 'data/figS4_sweep_means.dat' index a u 3:2:5 w image, \
       '' index a u 3:2:(sprintf('%.3f',$5)):($5<0.68?0xFFFFFF:0x000000) w labels tc rgb variable font FONT.',7'
}
unset multiplot

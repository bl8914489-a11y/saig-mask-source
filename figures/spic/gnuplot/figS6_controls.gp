# Fig. S6: six control arms on camel, dog, flamingo (data/figS6_controls.dat). Bars: mean of 3.
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.3in,2.6in font FONT.',8' enhanced
set output 'out/supp/Fig_S6.pdf'
array C[3]=[C_CAM,C_DOG,C_FLA]; array PT[3]=[6,4,8]; array OFF[3]=[-0.17,0,0.17]; array N[3]=['camel','dog','flamingo']
set lmargin 8; set rmargin 16; set tmargin 1.8; set bmargin 3.4
set xrange [-0.6:5.6]; set yrange [0:1.1]; set ytics 0,0.2,1.0 format '%.1f'
set xtics ("B0" 0, "Attention\ngate" 1, "Prior\ngate" 2, "M5\nno mask" 3, "M6\nGT mask" 4, "M3\nrefined" 5) scale 0 font FONT.',7'
set grid ytics lc rgb '#EDEDED' lw 0.5
set ylabel 'ID-S (DINOv2 CLS cosine)' offset 1,0
set label 9 'identity collapses' at 3,0.22 center font FONT.',7' tc rgb '#6B6B6B'
set key at screen 0.99,0.6 right center Left reverse samplen 1.5 spacing 1.2 font FONT.',7'
D='data/figS6_controls.dat'
plot D u ($1-0.32):5:(0.64):(0) skip 2 w vectors nohead lw 2.2 lc rgb '#000000' t 'mean (n = 3)', \
     D u 1:(1.05):(sprintf('%.2f',$5)) skip 2 w labels center font FONT.',7', \
     for [k=1:3] D u ($1+OFF[k]):(column(1+k)) skip 2 w p pt PT[k] ps 0.7 lw 1.3 lc rgb C[k] t N[k]

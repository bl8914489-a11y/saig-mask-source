# Figure 2: per-sequence AUROC of the first-frame-mass gate and the centered prior (main set, n = 8).
# Data: data/fig2_main_auroc.dat (results package metrics/auroc_gid.csv), sorted by prior AUROC.
load 'gnuplot/style.gp'
set terminal pdfcairo size 3.5in,2.7in font FONT.',8' enhanced
set output 'out/Figure_2.pdf'
set lmargin 9; set rmargin 2; set tmargin 1.6; set bmargin 6.2
set xrange [0.48:1.0]; set yrange [0.4:8.6]
set xtics 0.5,0.1,1.0 format '%.1f'
set ytics scale 0 font FONT.',7'
set grid xtics lc rgb '#E6E6E6' lw 0.5
set border 1
set xlabel 'AUROC vs first-frame subject mask' font FONT.',8' offset 0,0.2
set arrow 1 from 0.5,0.4 to 0.5,8.6 nohead dt 2 lc rgb C_GREY lw 0.8
set arrow 2 from 0.75,0.4 to 0.75,8.6 nohead dt 2 lc rgb C_GREY lw 0.8
set label 1 'chance' at 0.5,8.95 center font FONT.',7' tc rgb '#6B6B6B'
set label 2 'pass line (0.75)' at 0.75,8.95 center font FONT.',7' tc rgb '#6B6B6B'
set key at screen 0.06,0.015 left bottom Left reverse samplen 0.8 spacing 1.15 font FONT.',7' maxrows 2
plot 'data/fig2_main_auroc.dat' u 3:1:($4-$3):(0):ytic(2) skip 1 w vectors nohead lc rgb '#BDBDBD' lw 1.2, \
     '' u 4:1 skip 1 w p pt 5 ps 0.55 lc rgb C_PRIOR t 'Centered prior, no model (mean 0.914)', \
     '' u 3:1 skip 1 w p pt 6 ps 0.6 lw 1.4 lc rgb C_GATE t 'First-frame mass gate, CogVideoX-5b (mean 0.617)'

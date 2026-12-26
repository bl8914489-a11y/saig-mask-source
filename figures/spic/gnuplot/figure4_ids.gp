# Figure 4: ID-S per arm on the eight centered sequences (category-changing edits).
# Data: data/fig4_ids_per_sequence.dat (R5 analysis r5_ids_vs_editgain.csv);
# data/fig4_ids_summary.dat: mean and sequence-paired bootstrap 95% CI (20,000 draws; Table 9 of the manuscript).
load 'gnuplot/style.gp'
set terminal pdfcairo size 3.5in,2.7in font FONT.',8' enhanced
set output 'out/Figure_4.pdf'
set lmargin 8; set rmargin 2; set tmargin 1; set bmargin 4.2
set xrange [0.6:3.4]; set yrange [0:1.0]
set ytics 0,0.2,1.0 format '%.1f'
set xtics ("B0\n(external mask)" 1, "Prior gate\n(centered Gaussian)" 2, "Attention gate\n(first-frame mass)" 3) scale 0 font FONT.',7'
set grid ytics lc rgb '#EDEDED' lw 0.5
set ylabel 'ID-S (DINOv2 CLS cosine)' font FONT.',8' offset 1,0
set key at graph 0.03,0.98 left top Left reverse samplen 1.5 spacing 1.1 font FONT.',7'
P='data/fig4_ids_per_sequence.dat'; S='data/fig4_ids_summary.dat'
plot P u (1):2:(1):($3-$2) skip 1 w vectors nohead lc rgb '#BDBDBD' lw 0.8, \
     P u (2):3:(1):($4-$3) skip 1 w vectors nohead lc rgb '#BDBDBD' lw 0.8, \
     P u (1):2 skip 1 w p pt 7 ps 0.3 lc rgb '#8C8C8C' t 'Single sequence (n = 8)', \
     P u (2):3 skip 1 w p pt 7 ps 0.3 lc rgb '#8C8C8C', \
     P u (3):4 skip 1 w p pt 7 ps 0.3 lc rgb '#8C8C8C', \
     S u 2:3:4:5 skip 1 w yerrorlines pt 7 ps 0.8 lw 1.8 lc rgb '#000000' t 'Mean, bootstrap 95% CI'

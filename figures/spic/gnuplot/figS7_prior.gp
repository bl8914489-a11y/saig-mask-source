# Fig. S7: the centered prior's two parameters. (a) prior AUROC vs subject offset (data/figS7a_prior_offset.dat);
# (b) prior shifted by 0-12 px on both axes, mean and min-max over 8 sequences (data/figS7b_shift.dat).
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.3in,2.7in font FONT.',8' enhanced
set output 'out/supp/Fig_S7.pdf'
set fit quiet; set fit logfile '/dev/null'
f(x)=a+b*x; fit f(x) 'data/figS7a_prior_offset.dat' u 2:3 skip 2 via a,b
stats 'data/figS7a_prior_offset.dat' u 2:3 skip 2 nooutput
set multiplot
set origin 0,0; set size 0.5,1; set lmargin 9; set rmargin 2; set tmargin 1.6; set bmargin 3.4
set label 1 '{/:Bold a}' at screen 0.01,0.96 font FONT.',9'
set xrange [2:19]; set yrange [0.78:0.99]; set ytics 0.80,0.05,0.95 format '%.2f'
set xlabel 'Subject-centroid offset from image center (px)'
set ylabel 'Prior AUROC' offset 1,0
set grid ytics lc rgb '#EDEDED' lw 0.5
set label 3 "camel, cows, elephant,\ngoat, rhino" at 5.2,0.925 left font FONT.',7' tc rgb '#4D4D4D'
set label 2 sprintf("r = %.3f\nslope = %.4f AUROC/px", STATS_correlation, b) at graph 0.97,0.95 right font FONT.',7'
plot f(x) w l dt 2 lw 0.9 lc rgb '#000000', \
     'data/figS7a_prior_offset.dat' u 2:3 skip 2 w p pt 6 ps 0.6 lw 1.1 lc rgb '#000000', \
     '' u 2:3:((strcol(1) eq 'bear' || strcol(1) eq 'dog' || strcol(1) eq 'flamingo') ? strcol(1) : '') skip 2 w labels offset 0,-0.9 font FONT.',7' tc rgb '#4D4D4D'
unset label
set origin 0.5,0; set label 1 '{/:Bold b}' at screen 0.51,0.96 font FONT.',9'
set xrange [-1:14.5]; set xtics (0,4,8,12); set yrange [0.45:1.05]; set ytics 0.5,0.1,1.0 format '%.1f'
set xlabel 'Shift of prior center (px, both axes)'
set key at graph 0.98,0.98 right top Left reverse samplen 2 font FONT.',7'
plot 'data/figS7b_shift.dat' u 1:2:3:4 skip 2 w yerrorlines pt 7 ps 0.6 lw 1.3 lc rgb C_XATT t 'shifted prior: mean, min–max (n = 8)', \
     '' u ($1+0.4):($2+0.012):(sprintf('%.3f',$2)) skip 2 w labels left font FONT.',7', \
     0.617 w l dt 2 lw 1.1 lc rgb C_GATE t 'attention gate mean 0.617'
unset multiplot

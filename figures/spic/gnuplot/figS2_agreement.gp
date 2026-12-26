# Fig. S2: inter-arm pixel agreement over time (data/figS2_{mae,ssim}_wide.dat from pixel_per_t.csv;
# 3 sequences x 5 time stamps). Thick: mean of the three sequences; thin: one sequence.
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.3in,2.7in font FONT.',8' enhanced
set output 'out/supp/Fig_S2.pdf'
array L[3]=['attention gate vs prior gate','B0 vs attention gate','B0 vs prior gate']
array C[3]=['#009E73','#D55E00','#0072B2']; array PT[3]=[7,5,9]; array DT[3]=[1,2,3]
set xrange [1.6:10.4]; set xtics 2,2,10
set xlabel 'Time stamp (s)'
set multiplot
set origin 0,0.15; set size 0.5,0.85; set lmargin 9; set rmargin 2; set bmargin 3.2; set tmargin 1.4
set ylabel 'MAE (gray levels; lower = closer)' offset 1,0
set label 1 '{/:Bold a}' at screen 0.01,0.96 font FONT.',9'
F='data/figS2_mae_wide.dat'
plot for [k=0:2] for [j=1:3] F u 1:(column(2+4*k+j-1)) skip 1 w l lw 0.6 dt DT[k+1] lc rgb C[k+1], \
     for [k=0:2] F u 1:(column(5+4*k)) skip 1 w lp lw 1.8 pt PT[k+1] ps 0.6 dt DT[k+1] lc rgb C[k+1]
unset label 1
set origin 0.5,0.15; set ylabel 'SSIM (higher = closer)'; set ytics format '%.2f'
set label 1 '{/:Bold b}' at screen 0.51,0.96 font FONT.',9'
F='data/figS2_ssim_wide.dat'
plot for [k=0:2] for [j=1:3] F u 1:(column(2+4*k+j-1)) skip 1 w l lw 0.6 dt DT[k+1] lc rgb C[k+1], \
     for [k=0:2] F u 1:(column(5+4*k)) skip 1 w lp lw 1.8 pt PT[k+1] ps 0.6 dt DT[k+1] lc rgb C[k+1]
unset label 1
set origin 0,0; set size 1,0.15; unset border; unset tics; unset xlabel; unset ylabel
set xrange [0:1]; set yrange [0:1]; set lmargin 0; set rmargin 0; set tmargin 0; set bmargin 0
set key at screen 0.5,0.13 center top horizontal Left reverse samplen 2.5 width 2 font FONT.',7'
plot for [k=1:3] NaN w lp lw 1.8 pt PT[k] ps 0.6 dt DT[k] lc rgb C[k] t L[k]
unset multiplot

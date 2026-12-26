# Figure 3: position dependence of four mask sources over 16 DAVIS-2017 sequences.
# Data: data/fig3_position.dat (R5 analysis r5_position_table.csv; margins = read-out minus prior of the same backbone).
# Lines: least-squares fits (gnuplot fit). Bar in (b): bootstrap 95% CI of the cross-attention crossover,
# -1.2 to 13.3 px (R6 analysis crossover_bootstrap.csv, 20,000 resamples).
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.5in,3.0in font FONT.',8' enhanced
set output 'out/Figure_3.pdf'
set fit quiet; set fit logfile '/dev/null'
f1(x)=a1+b1*x; f2(x)=a2+b2*x; f3(x)=a3+b3*x; f4(x)=a4+b4*x
g2(x)=c2+d2*x; g3(x)=c3+d3*x; g4(x)=c4+d4*x
D='data/fig3_position.dat'
fit f1(x) D u 2:5 skip 1 via a1,b1
fit f2(x) D u 2:4 skip 1 via a2,b2
fit f3(x) D u 2:7 skip 1 via a3,b3
fit f4(x) D u 2:8 skip 1 via a4,b4
fit g2(x) D u 2:9 skip 1 via c2,d2
fit g3(x) D u 2:10 skip 1 via c3,d3
fit g4(x) D u 2:11 skip 1 via c4,d4
print sprintf('slopes prior %.4f gate %.4f R1 %.4f R2 %.4f', b1,b2,b3,b4)
print sprintf('crossovers gate %.1f R1 %.1f R2 %.1f', -c2/d2, -c3/d3, -c4/d4)
set multiplot
set xrange [-1:42]; set xtics 0,10,40
set xlabel 'Subject offset from frame center (px)' font FONT.',8' offset 0,0.3
set grid ytics lc rgb '#EDEDED' lw 0.5
# panel a
set origin 0,0.17; set size 0.5,0.83
set lmargin 8; set rmargin 2; set tmargin 1.5; set bmargin 3.2
set yrange [0:1.05]; set ytics 0,0.2,1.0 format '%.1f'
set ylabel 'AUROC vs subject mask' font FONT.',8' offset 1.2,0
set label 11 '{/:Bold a}' at graph -0.17,1.07 font FONT.',9'
plot D u 2:5 skip 1 w p pt 5 ps 0.45 lc rgb C_PRIOR, f1(x) w l lw 1.2 lc rgb C_PRIOR, \
     D u 2:4 skip 1 w p pt 6 ps 0.5 lw 1.2 lc rgb C_GATE, f2(x) w l lw 1.2 dt 2 lc rgb C_GATE, \
     D u 2:7 skip 1 w p pt 8 ps 0.5 lw 1.2 lc rgb C_WANM, f3(x) w l lw 1.2 dt 3 lc rgb C_WANM, \
     D u 2:8 skip 1 w p pt 13 ps 0.6 lc rgb C_XATT, f4(x) w l lw 1.4 lc rgb C_XATT
unset label 11
# panel b
set origin 0.5,0.17; set size 0.5,0.83
set yrange [-0.9:0.5]; set ytics -0.8,0.2,0.4 format '%.1f'
set ylabel 'Margin over centered prior (AUROC)' font FONT.',8' offset 1.2,0
set label 12 '{/:Bold b}' at graph -0.17,1.07 font FONT.',9'
set arrow 1 from -1,0 to 42,0 nohead lc rgb '#000000' lw 0.6
set arrow 2 from 39.23,-0.9 to 39.23,0.5 nohead dt 2 lc rgb C_GREY lw 0.8
set label 13 'largest offset' at 38.6,-0.62 right font FONT.',7' tc rgb '#6B6B6B'
set arrow 3 from -1.2,-0.80 to 13.3,-0.80 heads size screen 0.006,90 lc rgb C_XATT lw 1.6
set label 14 'cross-attention crossover 6.7 px (95% CI)' at 14.5,-0.80 left font FONT.',7' tc rgb '#005A8C'
set label 15 'above 0: beats prior' at 0,0.43 left font FONT.',7' tc rgb '#6B6B6B'
plot D u 2:9 skip 1 w p pt 6 ps 0.5 lw 1.2 lc rgb C_GATE, g2(x) w l lw 1.2 dt 2 lc rgb C_GATE, \
     D u 2:10 skip 1 w p pt 8 ps 0.5 lw 1.2 lc rgb C_WANM, g3(x) w l lw 1.2 dt 3 lc rgb C_WANM, \
     D u 2:11 skip 1 w p pt 13 ps 0.6 lc rgb C_XATT, g4(x) w l lw 1.4 lc rgb C_XATT
# shared legend
unset label; unset arrow; unset xlabel; unset ylabel; unset grid
set origin 0,0; set size 1,0.17; set lmargin 0; set rmargin 0; set tmargin 0; set bmargin 0
unset border; unset tics; set xrange [0:1]; set yrange [0:1]
set key at screen 0.5,0.13 center top horizontal maxcols 2 Left reverse samplen 2.5 width 2 spacing 1.1 font FONT.',7'
plot NaN w lp pt 5 ps 0.45 lw 1.2 lc rgb C_PRIOR t 'Centered prior, no model (CogVideoX-5b grid)', \
     NaN w lp pt 6 ps 0.5 lw 1.2 dt 2 lc rgb C_GATE t 'First-frame mass, CogVideoX-5b (gate)', \
     NaN w lp pt 8 ps 0.5 lw 1.2 dt 3 lc rgb C_WANM t 'First-frame mass, Wan2.1', \
     NaN w lp pt 13 ps 0.6 lw 1.4 lc rgb C_XATT t 'Cross-attention to subject noun, Wan2.1'
unset multiplot

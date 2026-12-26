# Graphical abstract. (a) Mean AUROC on the 8 centered sequences (data/ga_centered_means.dat, from
# fig3_position.dat main rows). (b) Margin over the centered prior vs subject offset (data/fig3_position.dat).
# Usage: gnuplot -e "OUT='pdf'" or "OUT='png'"
load 'gnuplot/style.gp'
if (!exists("OUT")) OUT='pdf'
if (OUT eq 'png') { set terminal pngcairo size 2000,1000 font FONT.',24' enhanced; set output 'out/Graphical_Abstract.png'; FS=24; fs=21; LW=3 } \
else { set terminal pdfcairo size 6.6in,3.3in font FONT.',9' enhanced; set output 'out/Graphical_Abstract.pdf'; FS=9; fs=8; LW=1 }
set tics font FONT.','.fs
set fit quiet; set fit logfile '/dev/null'
D='data/fig3_position.dat'
g2(x)=c2+d2*x; g3(x)=c3+d3*x; g4(x)=c4+d4*x
fit g2(x) D u 2:9 skip 1 via c2,d2
fit g3(x) D u 2:10 skip 1 via c3,d3
fit g4(x) D u 2:11 skip 1 via c4,d4
set multiplot title '{/:Bold Centered benchmarks reward position; a position control separates attention read-outs}' font FONT.','.FS
# a
set origin 0,0; set size 0.47,0.9
set lmargin 17; set rmargin 2; set tmargin 2.2; set bmargin 3.2
set style fill solid 1.0 noborder; set boxwidth 0.6
set yrange [0.4:4.6]; set xrange [0:1.08]; set xtics 0,0.25,1.0 format '%.2f'
set ytics scale 0 font FONT.','.fs
set xlabel 'Mean AUROC, centered subjects (n = 8)' font FONT.','.fs offset 0,0.3
set label 1 'On centered subjects the prior ties the best read-out' at graph 0,1.07 font FONT.','.fs
set arrow 9 from 0.5,0.4 to 0.5,4.6 nohead dt 2 lc rgb C_GREY lw LW
plot 'data/ga_centered_means.dat' u (0.5*$3):1:(0.5*$3):(0.3):($4==1?0x4D4D4D:$4==2?0xB8326E:$4==3?0xB07800:0x0072B2):ytic(2) skip 1 w boxxyerror lc rgb variable, \
     '' u ($3+0.02):1:(sprintf('%.3f',$3)) skip 1 w labels left font FONT.','.fs
unset label 1; unset arrow 9; unset ytics; set ytics
# b
set origin 0.47,0; set size 0.53,0.9
set lmargin 9; set rmargin 3
set xrange [-1:42]; set yrange [-0.9:0.5]; set xtics 0,10,40 format '%g'; set ytics -0.8,0.4,0.4 format '%.1f'
set xlabel 'Subject offset from frame center (px)'
set ylabel 'Margin over prior' font FONT.','.fs offset 1,0
set grid ytics lc rgb '#EDEDED'
set label 1 'Off center, only cross-attention beats the prior' at graph 0,1.07 font FONT.','.fs
set arrow 1 from -1,0 to 42,0 nohead lc rgb '#000000' lw LW*0.6
set arrow 3 from -1.2,-0.80 to 13.3,-0.80 heads size screen 0.006,90 lc rgb C_XATT lw 2*LW
set label 4 'crossover 6.7 px (95% CI)' at 14.5,-0.80 left font FONT.','.fs tc rgb '#005A8C'
set label 5 'cross-attention' at 41,0.40 right font FONT.','.fs tc rgb '#005A8C'
set label 6 'first-frame mass' at 41,-0.30 right font FONT.','.fs tc rgb '#8E2758'
plot D u 2:9 skip 1 w p pt 6 ps (OUT eq 'png'?2.0:0.6) lw LW lc rgb C_GATE, g2(x) w l lw 1.2*LW dt 2 lc rgb C_GATE, \
     D u 2:10 skip 1 w p pt 8 ps (OUT eq 'png'?2.0:0.6) lw LW lc rgb C_WANM, g3(x) w l lw 1.2*LW dt 3 lc rgb C_WANM, \
     D u 2:11 skip 1 w p pt 13 ps (OUT eq 'png'?2.4:0.7) lc rgb C_XATT, g4(x) w l lw 1.5*LW lc rgb C_XATT
unset multiplot

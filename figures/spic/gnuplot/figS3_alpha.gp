# Fig. S3: gate strength alpha (data/figS3_alpha.dat). Dotted lines: B0 of the same sequence (no gate).
load 'gnuplot/style.gp'
set terminal pdfcairo size 6.3in,2.7in font FONT.',8' enhanced
set output 'out/supp/Fig_S3.pdf'
array C[3]=[C_CAM,C_DOG,C_FLA]; array PT[3]=[7,5,9]; array DT[3]=[1,2,3]; array N[3]=['camel','dog','flamingo']
array B0I[3]=[0.390,0.433,0.785]; array B0S[3]=[0.3075,0.2644,0.2661]
set xrange [0.22:0.8]; set xtics (0.3,0.5,0.7)
set xlabel 'Gate strength {/:Italic α}'
set multiplot
set origin 0,0.15; set size 0.5,0.85; set lmargin 9; set rmargin 2; set bmargin 3.2; set tmargin 1.4
set yrange [0.3:1.0]; set ytics 0.3,0.1,1.0 format '%.1f'
set ylabel 'ID-S (DINOv2 CLS cosine)' offset 1,0
set label 1 '{/:Bold a}' at screen 0.01,0.96 font FONT.',9'
plot for [k=1:3] 'data/figS3_alpha.dat' u 1:(column(1+k)) skip 2 w lp lw 1.4 pt PT[k] ps 0.6 dt DT[k] lc rgb C[k], \
     for [k=1:3] '+' u (0.25+0.5*$0/99):(B0I[k]) w l dt (1,2) lw 1 lc rgb C[k]
unset label 1
set origin 0.5,0.15; set yrange [0.235:0.315]; set ytics 0.24,0.02,0.30 format '%.2f'
set ylabel 'Sem-T (CLIP image–text cosine)'
set label 1 '{/:Bold b}' at screen 0.51,0.96 font FONT.',9'
set label 2 'Sem-T varies by ≤ 0.004' at graph 0.97,0.55 right font FONT.',7' tc rgb '#6B6B6B'
plot for [k=1:3] 'data/figS3_alpha.dat' u 1:(column(4+k)) skip 2 w lp lw 1.4 pt PT[k] ps 0.6 dt DT[k] lc rgb C[k], \
     for [k=1:3] '+' u (0.25+0.5*$0/99):(B0S[k]) w l dt (1,2) lw 1 lc rgb C[k]
unset label
set origin 0,0; set size 1,0.15; unset border; unset tics; unset xlabel; unset ylabel
set xrange [0:1]; set yrange [0:1]; set lmargin 0; set rmargin 0; set tmargin 0; set bmargin 0
set key at screen 0.5,0.13 center top horizontal Left reverse samplen 2.5 width 2 font FONT.',7'
plot for [k=1:3] NaN w lp lw 1.4 pt PT[k] ps 0.6 dt DT[k] lc rgb C[k] t N[k], NaN w l dt (1,2) lw 1 lc rgb '#000000' t 'B0 of the same sequence (no gate)'
unset multiplot

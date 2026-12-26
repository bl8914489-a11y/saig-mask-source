# Fig. S1: per-sequence wall-clock breakdown for B0 (data/figS1_runtime.dat).
load 'gnuplot/style.gp'
set terminal pdfcairo size 3.4in,2.9in font FONT.',8' enhanced
set output 'out/supp/Fig_S1.pdf'
set lmargin 9; set rmargin 4; set tmargin 1.4; set bmargin 6.2
set style fill solid 1.0 border lc rgb '#000000'
set xrange [0:7600]; set yrange [0.4:8.6]; set xtics 0,2000,6000 format "%'g"
set decimalsign locale 'C.UTF-8'
set xtics ('0' 0, '2,000' 2000, '4,000' 4000, '6,000' 6000)
set ytics scale 0
set xlabel 'Wall-clock time per sequence (s)'
set label 1 'ratio = mask / object edit' at graph 1,1.04 right font FONT.',7' tc rgb '#6B6B6B'
set key at screen 0.5,0.02 center bottom horizontal maxcols 2 Left reverse samplen 1 font FONT.',7'
D='data/figS1_runtime.dat'
plot D u ($3/2):1:($3/2):(0.3):ytic(2) skip 2 w boxxyerror lc rgb '#E69F00' t 'mask generation', \
     D u ($3+$4/2):1:($4/2):(0.3) skip 2 w boxxyerror fs pattern 4 lc rgb '#0072B2' t 'edit: object', \
     D u ($3+$4+$5/2):1:($5/2):(0.3) skip 2 w boxxyerror fs pattern 1 lc rgb '#56B4E9' t 'edit: style', \
     D u ($3+$4+$5+120):1:(sprintf('%.1f×',$6)) skip 2 w labels left font FONT.',7'

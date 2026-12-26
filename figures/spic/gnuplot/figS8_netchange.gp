# Fig. S8: net change to the subject by arm (data/figS8_net_points.dat from netchange_A.csv; 8 sequences x 5 frames).
# Points are spread evenly within each arm (sequence, then frame); bar: mean of 40.
load 'gnuplot/style.gp'
set terminal pdfcairo size 3.6in,3.2in font FONT.',8' enhanced
set output 'out/supp/Fig_S8.pdf'
set lmargin 9; set rmargin 2; set tmargin 1; set bmargin 7.4
set xrange [-0.5:2.75]; set yrange [-5:35]
set xtics ("B0\n(external mask)" 0, "Attention\ngate" 1, "Prior\ngate" 2) scale 0 font FONT.',7'
set ylabel "Net change to subject (gray levels)" offset 1,0
set grid ytics lc rgb '#EDEDED' lw 0.5
array PT[8]=[11,7,13,5,3,9,1,15]; array SN[8]=['bear','camel','cows','dog','elephant','flamingo','goat','rhino']
array AC[3]=['#0072B2','#B8326E','#4D4D4D']
set arrow 1 from -0.5,0 to 2.75,0 nohead dt 3 lw 0.8 lc rgb '#000000'
set key at screen 0.5,0.01 center bottom horizontal maxcols 4 Left reverse samplen 0.6 width -1 font FONT.',7'
D='data/figS8_net_points.dat'
plot for [s=0:7] D index 0 u ($2==s?$3:NaN):4:(AC[int($1)+1]) w p pt PT[s+1] ps 0.45 lw 0.8 lc rgb variable notitle, \
     D index 1 u ($1-0.3):2:(0.6):(0) w vectors nohead lw 2.2 lc rgb '#000000', \
     D index 1 u ($1+0.33):2:(sprintf('{/:Bold %.1f}',$2)) w labels left font FONT.',7', \
     for [s=0:7] NaN w p pt PT[s+1] ps 0.45 lw 0.8 lc rgb '#000000' t SN[s+1]

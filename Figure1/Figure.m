%%% import parameters
run('parameters.m')

%%% import data
load('record.mat')

%%% import function
F = function_1();




%%% Calulation


% seperate HRN to lHRNs and rHRNs
lhr_0 = record_hr(2:2:64,:);
lhr =circshift(lhr_0,[1,0]);
% index 64 is in the first group

rhr= record_hr(1:2:63,:);



% Population vector of HDNs, lHRNs and rHRNs
hd_pv = F.popuation_vector(record_hd,n_hd,(2*pi/n_hd),'row');
lhr_pv = F.popuation_vector(lhr,n_hr/2,0,'row');
rhr_pv = F.popuation_vector(rhr,n_hr/2,(2*pi/n_hr),'row');




%%% Error calculation

% pinning offset between head direction(visual cue) and heading representation
pin_off = record_heading-hd_pv;
pin_off = F.change_range(pin_off,-180,180,360);

% remove first 10-s data
pin_off_trim10 = F.data_select_time(pin_off,10,T,dt_record,'column');

%cumulative error between heading representation and real-time head direction
err_cum = pin_off-pin_off_trim10(1,1);
err_cum = F.change_range(err_cum,-180,180,360);


% scheduleBlocks of different blocks
% first column for start time and second column for end time
[light_t,dark_t] = F.ScheduleBlocks(1,t_block,t_visual_cue);

% mean and std of absolute errors within sliding windows for each block
[err_sw_light,err_sw_dark,err_sw_std_light,err_sw_std_dark] = F.ErrorBlock(t_w,dt_record,light_t,dark_t,err_cum);


%%% Tracing accuracy

% the changing rate of head direction
[v_light,v_dark] = F.changing_rate_calculate(record_heading,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);

% the changing rate of heading representation
[v_pva_light,v_pva_dark] = F.changing_rate_calculate(hd_pv,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);


% linear fitting
[k_light,b_light,r2_light] = F.linear_fitting(v_light,v_pva_light,-100,100,block_num);
[k_dark,b_dark,r2_dark] = F.linear_fitting(v_dark,v_pva_dark,-100,100,block_num);


%%% the full width at half maximum(FWHM, W_f) of HDNs
[W_f,W_f_mean,W_f_std] = F.cal_FWHM(record_hd,10,t_block,dt_record);



%%% Tuning curves of HRNs
range_heading = (0:45:360);
range_v = (-200:25:200);
tuning_curves = F.cal_tuning_curve(record_heading,record_v,record_hr,range_heading,range_v,light_t(1,1),light_t(1,2),dt_record);




%%% Print


fprintf('Data calculation:\n');
fprintf('\nFull width of half maximum: %.2f %c %.2f\n', W_f_mean,char(177),W_f_std);
for i  = 1:1:block_num
    fprintf(['\nBlock',num2str(i),'\n']);
    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_light(i),char(177),err_sw_std_light(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_light(i),char(178),r2_light(i));
    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_dark(i),char(177),err_sw_std_dark(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_dark(i),char(178),r2_dark(i));

end




% figure(1)
%figure('Renderer', 'painters');
figure('RendererMode','auto');
set(gcf,'unit','inch','position',[5 -1 8.5 11]);


%%% Activity of Ring neuron depends on the angular distance between
%%% preferred angle and the visual cue

subplot(9,4,5);
set(gca,'unit','inch','position',[4.25 8.5 1.2 1.2]);

Ring_index = ((1:n_r)*360/n_r)-180;
S_r = F.ring_activity(n_r,kappa,pi,'visual cue');

plot(Ring_index',S_r,'Color',[0,0.447 0.741],'LineWidth',1.5)

xlim([-180 180]);
ylim([0,1.05]);
xticks([-180 0 180])
yticks([0 0.5 1.0])
%xlabel('\Delta\it\theta \rm(°)','Position',[0,-0.23]);
xlabel('\it\theta\rm_i^{RN} - \it\mu_{\rm{cue}} \rm(°)','Position',[0,0-(1.05-0)*0.16]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
ylabel('\itS\rm_{RN,i}','Position',[-180-(180+180)*0.16,0.5]);
set(gca,'Fontsize',8);
box off



%%% velocity-related input to HRNs
subplot(9,4,1);
set(gca,'unit','inch','position',[6 8.5 1.2 1.2]);

v = (-200:0.1:200);
input_vel = F.vel_input(input_vel_max ,sat,v_0,v,n_hr);
input_r = input_vel(1,:); 
input_l = input_vel(2,:); 

plot(v,input_l,'Color',[0.13 0.745 0.43],'LineWidth',1.5)
hold on
plot(v,input_r,'Color',[0.9 0.525 0.198],'LineWidth',1.5)

xlim([-200 200]);
ylim([0,2]);
xticks([-200 -100 0 100 200])
yticks([0 0.5 1 1.5 2])
xlabel('\itv\rm_{mn} (°/s)','Position',[0,0-2*0.16]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
ylabel('\itI\rm^{mn}','Position',[-200-400*0.16,1]);
set(gca,'Fontsize',8);
set(gca, 'XTickLabelRotation', 0, 'YTickLabelRotation', 0);
box off

annotation('textbox',[0.795,0.825,0.03,0.008],'EdgeColor','none','String','lHRN')
annotation('textbox',[0.700,0.825,0.03,0.008],'EdgeColor','none','String','rHRN')
set(gca,'Fontsize',8);








%%% activity of HDNs
subplot(9,4,13);
set(gca,'unit','inch','position',[1.4 7.1 3.6 0.6]);

%imagesc(record_hd,[0,1])
step = 100;                                % 250001 -> 2501 列
xs = 1:step:size(record_hd,2);
imagesc(xs, 1:size(record_hd,1), record_hd(:,xs));
caxis([0 1]);
set(gca,'ydir','normal')
hold on
scatter(record_t/dt_record,record_heading/360*n_hd,3,[1 0 0],'filled')

xticks([100000 105000 110000 115000 120000])
yticks([1 32 64])
xlim([100000,120000]);
ylim([0,64]);
ylabel('HDN (°)','position',[98250 32]);
set(gca,'YTickLabel',{'0','180','360'})
yyaxis right
yticks([0 180 360])
ylim([0,360]);
ylabel('\it\mu\rm_{cue} (°)','position',[121500 180]);
set(gca,'ycolor',[1 0 0])
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'XTicklabel',[]);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% colorbar
c = colorbar('horiz');
c.Position(1) = 0.432+0.3/8.5;
c.Position(2) = 0.739-0.4/11;
c.Position(3) = 0.12;
c.Position(4) = 0.009;
set(c,'YTick',[])
set(gca,'Fontsize',8);
set(gca,'ydir','normal')
annotation('textbox',[0.387+0.3/8.5,0.747-0.37/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','\itS\rm_{HDN}')
annotation('textbox',[0.424+0.3/8.5,0.757-0.4/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','0')
annotation('textbox',[0.538+0.3/8.5,0.757-0.4/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','1')



%%% Error of heading representation
subplot(9,4,25);
set(gca,'unit','inch','position',[1.4 6.7 3.6 0.3]);
err_cum = circshift(err_cum, -40);
plot(record_t, err_cum,'k.','Markersize',1)
% err_cum;
indice = find(record_t == 1000);
xlim([1000,1200]);
ylim([-15,15]);
xticks([1000 1050 1100 1150 1200])
yticks([-15 0 15])
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'XTickLabel',{'1000','','1100','','1200'})
xlabel('Time (s)','position',[1100 -35]);
ylabel('\itd\rm_{cue}(°)','position',[985 0]);
set(gca,'Fontsize',8);
set(gca, 'XTickLabelRotation', 0, 'YTickLabelRotation', 0);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

%%% activity of lHRNs
% subplot(9,4,19);
% set(gca,'unit','inch','position',[3.6 5.5 3.6 0.6]);
ax = axes('Parent', gcf, 'Units', 'inches', 'Position', [3.6, 5.45, 3.6, 0.6]);

%imagesc(ax, flipud(lhr),[0,0.7])
step = 100;
flhr=flipud(lhr);
xs = 1:step:size(flhr,2);
imagesc(ax, xs, 1:size(flhr,1), flhr(:,xs));
caxis(ax, [0 0.7]);

xticks([100000 105000 110000 115000 120000])
yticks([1 16 32])
xlim([100000,120000]);
ylim([0,32]);
ylabel('lHRN (°)','position',[98250 16]);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'XTicklabel',[]);
set(gca,'YTickLabel',{'360','180','0'})

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar('horiz');
c.Position(1) = 0.432+2.5/8.5;
c.Position(2) = 0.604-0.55/11;
c.Position(3) = 0.12;
c.Position(4) = 0.009;
set(c,'YTick',[])
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

annotation('textbox',[0.387+2.5/8.5,0.612-0.55/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','\itS\rm_{lHRN}')
annotation('textbox',[0.424+2.5/8.5,0.621-0.55/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','0')
annotation('textbox',[0.536+2.5/8.5,0.621-0.55/11,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','0.7')


%%% heading representation of lHRNs
%%% population vector of lHRNs and head direction
subplot(9,4,28);
set(gca,'unit','inch','position',[3.6 5.0 3.6 0.4]);

yyaxis left
scatter(record_t,lhr_pv,18,[0.929 0.594 0.125],'filled')
set(gca,'ycolor',[0.929 0.594 0.125])
xticks([1000 1050 1100 1150 1200])
set(gca,'XTickLabel',{'1000','','1100','','1200'})
yticks([0 180 360])
ylabel('\it\mu\rm_{PVA}^{lHRN} (°)','position',[985 180]);
xlim([1000,1200]);
ylim([0,360]);

hold on
yyaxis right
yticks([0 180 360])
ylim([0,360]);
scatter(record_t,record_heading,2,[1 0 0],'filled')
ylabel('\it\mu\rm_{cue} (°)','position',[1215 130]);
set(gca,'ycolor',[1 0 0])
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'XTickLabel',{'1000','','1100','','1200'})

xlabel('Time (s)','position',[1100 -170]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on







%%% tracing accuracy
subplot(9,4,1);
set(gca,'unit','inch','position',[6 6.7 1.2 1.1]);

scatter(v_light, v_pva_light,1,[0.75 0.75 0.75],'filled')
hold on

line_x = [-200,200];
range_step = 25;
range = (-200:range_step:200);
range_x = range(1:1:end-1)+range_step/2;
v_pva_light_mean = F.binned_v_cal(v_light,v_pva_light,range,block_num);
hold on
scatter(range_x, v_pva_light_mean,15,[0,0.447 0.741],'filled')

hold on
plot(line_x,(k_light(1)*line_x+b_light(1)),'Color',[0,0.447 0.741],'LineWidth',1.5);
annotation('textbox',[0.705,0.72-0.4/11,0.10,0.008],'EdgeColor','none','String',['\it{k}\rm_{cue} = ',num2str(k_light,'%.2f')])

xticks([-200 -100 0 100 200]);
yticks([-200 -100 0 100 200])
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'XTickLabel',{'-200','','0','','200'})
set(gca,'YTickLabel',{'-200','','0','','200'})
xlim([-200,200]);
ylim([-200,200]);
set(gca,'Fontsize',8);
xlabel('\itv\rm_{cue} (°/s)','position',[0 -200-400*0.16]);
ylabel('\itv\rm_{PVA}^{HDN} (°/s)','position',[-200-400*0.16 0]);
set(gca, 'XTickLabelRotation', 0, 'YTickLabelRotation', 0);
box off




%%% tuning curve of HRN
subplot(9,4,2);
set(gca,'unit','inch','position',[1.4 4.95 1.1 1.05]);

chosing_index = 46;
tuning_curve = squeeze(tuning_curves(chosing_index,:,:));
imagesc(flipud(tuning_curve),[0,0.7])
% max(tuning_curve)
colormap(gca)
% ylim([8.5,0.5])
% set(gca, 'YDir', 'reverse');
yticks([0.5 4.5 8.5])
xticks([0.5 8.5 16.5])
set(gca,'XTickLabel',{'-200','0','200'})
set(gca,'YTickLabel',{'360','180','0'})
xlabel('\itv\rm_{mn} (°/s)','position',[8.5 9.8]);
%ylabel('\it\mu\rm_h_d (°)','position',[-3 4.5]);
ylabel('\it\mu\rm_{PVA}^{HDN} (°)','position',[-3.25 4.5]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on
c = colorbar;
c.Position(1) = 0.848-4.6/8.5;
c.Position(2) = 0.5-0.55/11;
c.Position(3) = 0.012;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.7'})
set(gca,'Fontsize',8);
set(gca,'ydir','normal')
annotation('textbox',[0.841-4.7/8.5,0.562,0.03,0.008],'EdgeColor','none','Fontsize',8,'String','\itS\rm_{lHRN}')


% hold on
subplot(13,5,1);
set(gca,'unit','inch','position',[1.4 8.25 4.45*0.52 3.06*0.52]);
setup = imread('setup-2.png');
imshow(setup)
% subplot(13,5,15);
% set(gca,'unit','inch','position',[4.35 7.3 4.04*0.75 1.3*0.75]);
% imshow(hrhd2)
label_a = annotation('textbox',[0.115,0.855,0.2,0.05],'EdgeColor','none','String','a');
label_a.FontSize = 11;
label_a.FontWeight ='bold';
label_b = annotation('textbox',[0.115,0.715-0.4/11,0.2,0.05],'EdgeColor','none','String','d');
label_b.FontSize = 11;
label_b.FontWeight ='bold';
label_c = annotation('textbox',[0.47,0.855,0.2,0.05],'EdgeColor','none','String','b');
label_c.FontSize = 11;
label_c.FontWeight ='bold';
label_c = annotation('textbox',[0.67,0.855,0.2,0.05],'EdgeColor','none','String','c');
label_c.FontSize = 11;
label_c.FontWeight ='bold';
label_d = annotation('textbox',[0.65,0.715-0.4/11,0.2,0.05],'EdgeColor','none','String','e');
label_d.FontSize = 11;
label_d.FontWeight ='bold';
label_e = annotation('textbox',[0.115,0.58-0.55/11,0.2,0.05],'EdgeColor','none','String','f');
label_e.FontSize = 11;
label_e.FontWeight ='bold';
label_f = annotation('textbox',[0.35,0.58-0.55/11,0.2,0.05],'EdgeColor','none','String','g');
label_f.FontSize = 11;
label_f.FontWeight ='bold';

% exportgraphics(gcf, 'figure_1.pdf', 'ContentType', 'image', 'Resolution', 600);
exportgraphics(gcf, 'figure_1.pdf', 'ContentType', 'vector');
% print('figure_1.pdf', '-dpdf', '-r600');
% print('figure_2.png', '-dpng', '-r1200');
%print('myfigure_300dpi-4.png', '-dpng', '-r300');
%%% import parameters
run('parameters.m')

%%% import data
if strcmpi(pla_type_HR_HD, 'Sigmoid')
    load('record.mat')
    load('record_pre_learning.mat')
    load('W_HR_HD_record.mat')
elseif strcmpi(pla_type_HR_HD, 'linear')
    load('record_lin.mat')
    load('record_pre_learning.mat')
    load('W_HR_HD_record_lin.mat')
end


%%% import function
F = function_2();


%%% Calulation


%%%
%%% Pre-learning
%%%



% seperate HRN to lHRNs and rHRNs
lhr_0_pre = record_hr_0(2:2:64,:);
lhr_pre =circshift(lhr_0_pre,[1,0]);
% index 64 is in the first group

rhr_pre = record_hr_0(1:2:63,:);


% Population vector of HDNs, lHRNs and rHRNs
hd_pv_pre = F.popuation_vector(record_hd_0,n_hd,(2*pi/n_hd),'row');
lhr_pv_pre = F.popuation_vector(lhr_pre,n_hr/2,0,'row');
rhr_pv_pre = F.popuation_vector(rhr_pre,n_hr/2,(2*pi/n_hr),'row');



%%% Offset

% offset between HRNs and HDNs
off_l_pre = hd_pv_pre - lhr_pv_pre;
off_l_pre = F.change_range(off_l_pre,-180,180,360);% offset from lHRNs to HDNs

off_r_pre = hd_pv_pre - rhr_pv_pre;
off_r_pre = F.change_range(off_r_pre,-180,180,360);% offset from rHRNs to HDNs


% the activity of lHRN/rHRN in the PVA-estimated direction
s_lHR_pv_pre = F.shr_at_PVA(n_hr/2,0,lhr_pv_pre,lhr_pre);
s_rHR_pv_pre = F.shr_at_PVA(n_hr/2,(360/n_hr),rhr_pv_pre,rhr_pre);


% select data with visual cue
v_prelight = F.data_select_time(record_v_0,0,t_visual_cue,dt_record,'column');

off_l_prelight = F.data_select_time(off_l_pre,0,t_visual_cue,dt_record,'column');
off_r_prelight = F.data_select_time(off_r_pre,0,t_visual_cue,dt_record,'column');

s_lHR_pv_prelight = F.data_select_time(s_lHR_pv_pre,0,t_visual_cue,dt_record,'column');
s_rHR_pv_prelight = F.data_select_time(s_rHR_pv_pre,0,t_visual_cue,dt_record,'column');

% mean and std of   l-offset with visual cue in velocity bins (-180:45:180);
[l_offstd_prelight_vbin1,l_offave_prelight_vbin1] = F.binned_mean(v_prelight,off_l_prelight,range_v_off);

% mean and std of r-offset with visual cue in velocity bins (-180:45:180);
[r_offstd_prelight_vbin1,r_offave_prelight_vbin1] = F.binned_mean(v_prelight,off_r_prelight,range_v_off);




%%% Error calculation

% pinning offset between head direction(visual cue) and heading representation
pin_off_pre = record_heading_0-hd_pv_pre;
pin_off_pre = F.change_range(pin_off_pre,-180,180,360);

% remove first 10-s data
pin_off_pretrim10 = F.data_select_time(pin_off_pre,10,t_block,dt_record,'column');

%cumulative error between heading representation and real-time head direction
err_cum_pre = pin_off_pre-pin_off_pretrim10(1,1);
err_cum_pre = F.change_range(err_cum_pre,-180,180,360);


% scheduleBlocks of different blocks
% first column for start time and second column for end time
[light_t_pre,dark_t_pre] = F.ScheduleBlocks(1,t_block,t_visual_cue);

% mean and std of absolute errors within sliding windows for each block
[err_sw_prelight,err_sw_predark,err_sw_std_prelight,err_sw_std_predark] = F.ErrorBlock(t_w,dt_record,light_t_pre,dark_t_pre,err_cum_pre);





%%% Tracing accuracy

% the changing rate of head direction
[v_prelight_2,v_predark_2] = F.changing_rate_calculate(record_heading_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);

% the changing rate of heading representation
[v_pva_prelight,v_pva_predark] = F.changing_rate_calculate(hd_pv_pre,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);


% linear fitting
[k_prelight,b_prelight,r2_prelight] = F.linear_fitting(v_prelight_2,v_pva_prelight,-100,100,1);
[k_predark,b_predark,r2_predark] = F.linear_fitting(v_predark_2,v_pva_predark,-100,100,1);



%%%
%%% Learning
%%%


% seperate HRN to lHRNs and rHRNs
W_HR_HD_r = W_HR_HD_record(:,1:2:63,:);
W_HR_HD_l_0 = W_HR_HD_record(:,2:2:64,:);
W_HR_HD_l = circshift(W_HR_HD_l_0,[0,1,0]);

lhr_0 = record_hr(2:2:64,:);
lhr =circshift(lhr_0,[1,0]);
% index 64 is in the first group
rhr= record_hr(1:2:63,:);


%%% connection shift
% connection shift of each lHRN/ rHRN
lcs = F.connection_shift(W_HR_HD_l,n_hd,(2*pi/n_hd),n_hr/2, 0,'row');
rcs = F.connection_shift(W_HR_HD_r,n_hd,(2*pi/n_hd),n_hr/2, (2*pi/n_hr),'row');

% mean and std of connection shifts between all lHRNs\rHRNs
lcs_ave = mean(lcs);
lcs_std = std(lcs);

rcs_ave = mean(rcs);
rcs_std = std(rcs);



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
[light_t,dark_t] = F.ScheduleBlocks(block_num,t_block,t_visual_cue);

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


%%

%%% Print Data analysis


fprintf('Data calculation:\n');
fprintf('\nPre-learning,\n');

fprintf('With visual cue\n');
fprintf('E = %.2f %c %.2f\n', err_sw_prelight(1),char(177),err_sw_std_prelight(1));
fprintf('k = %.2f, R%c = %.2f\n', k_prelight(1),char(178),r2_prelight(1));

fprintf('when v %c (135°/s,180°/s](CCW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(end),char(177),l_offstd_prelight_vbin1(end));
fprintf('%cR = %.2f %c %.2f\n', char(916),r_offave_prelight_vbin1(end),char(177),r_offstd_prelight_vbin1(end));
fprintf('when v %c (-180°/s,-135°/s](CW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(1),char(177),l_offstd_prelight_vbin1(1));
fprintf('%cR  = %.2f %c %.2f\n',char(916), r_offave_prelight_vbin1(1),char(177),r_offstd_prelight_vbin1(1));

fprintf('Darkness\n');
fprintf('E = %.2f %c %.2f\n', err_sw_predark(1),char(177),err_sw_std_predark(1));
fprintf('k = %.2f, R%c = %.2f\n', k_predark(1),char(178),r2_predark(1));

for i  = 1:1:block_num

    j = fix(t_block*i/dt_W_record)+1;


    fprintf(['\nBlock',num2str(i),'\n']);

    fprintf('Conection Shift\n');
    fprintf('lCS = %.2f %c %.2f\n', lcs_ave(j),char(177),lcs_std(j));
    fprintf('rCS = %.2f %c %.2f\n', rcs_ave(j),char(177),rcs_std(j));

    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_light(i),char(177),err_sw_std_light(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_light(i),char(178),r2_light(i));

    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_dark(i),char(177),err_sw_std_dark(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_dark(i),char(178),r2_dark(i));

end




%%

%%% Figure

figure('Renderer','painters')
set(gcf,'unit','inch','position',[5 -0.5 8.5 11]);



% offset between lHRNs and HDNs vaires with velocity
subplot(12,16,1);
set(gca,'unit','inch','position',[4.4 9.1 1 0.8]);

scatter(v_prelight,off_l_prelight,1,[0.75 0.75 0.75],'filled')
hold on

range_step = 25;
range = (-200:range_step:200);
range_x = range(1:1:end-1)+range_step/2;
[~,l_offave_pre_vbin2] = F.binned_mean(v_prelight,off_l_prelight,range);
scatter(range_x , l_offave_pre_vbin2, 10,[0.13 0.745 0.43],'filled')
hold on

line_x = [-200,200];
line_y = [0,0];
plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);

yticks([-90 -45 0 45 90])
xticks([-200 -100 0 100 200])
xlim([-200,200]);
ylim([-90,90]);
set(gca,'XTickLabel',{'-200','','0','','200'})
set(gca,'YTickLabel',{'-90','','0','','90'})
xlabel('\itv\rm_{mn} (°/s)','position',[0 -130]);
ylabel('\it\Delta\rm_l (°)','position',[-270 0]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'XTickLabelRotation',0);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% offset between rHRNs and HDNs vaires with velocity
subplot(12,16,1);
set(gca,'unit','inch','position',[4.4 7.9 1 0.8]);

scatter(v_prelight,off_r_prelight,1,[0.75 0.75 0.75],'filled')
hold on

[~,r_offave_pre_vbin2] = F.binned_mean(v_prelight,off_r_prelight,range);
scatter(range_x , r_offave_pre_vbin2, 10,[0.9 0.525 0.198],'filled')
hold on

line_x = [-200,200];
line_y = [0,0];
plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);

yticks([-90 -45 0 45 90])
xticks([-200 -100 0 100 200])
xlim([-200,200]);
ylim([-90,90]);
set(gca,'XTickLabel',{'-200','','0','','200'})
set(gca,'YTickLabel',{'-90','','0','','90'})
xlabel('\itv\rm_{mn} (°/s)','position',[0 -130]);
ylabel('\it\Delta\rm_r (°)','position',[-270 0]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'XTickLabelRotation',0);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% % offset between lHRNs and HDNs vaires with neuron activity of lHR at
% % PVA-estimated direction
% subplot(12,16,1);
% set(gca,'unit','inch','position',[5.9 9.1 1 0.8]);
% 
% scatter(s_lHR_pv_prelight,off_l_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% range_step = 0.01;
% range = (0:range_step:max(s_lHR_pv_prelight));
% range_x = range(1:1:end-1)+range_step/2;
% [~,l_offave_pre_sbin] = F.binned_mean(s_lHR_pv_prelight,off_l_prelight,range);
% scatter(range_x, l_offave_pre_sbin,10,[0.13 0.745 0.43],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% yticks([-15 0 30 60])
% xticks([0.2 0.4 0.6])
% xlim([0.05,0.7]);
% ylim([-15,60]);
% xlabel('\itS\rm^{lHRN}','position',[0.375 -30]);
% ylabel('\it\Delta\rm_l (°)','position',[-0.08 22.5]);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'Fontsize',8);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on
% 
% 
% 
% % offset between rHRNs and HDNs vaires with neuron activity of rHR at
% % PVA-estimated direction
% subplot(12,16,1);
% set(gca,'unit','inch','position',[5.9 7.9 1 0.8]);
% scatter(s_rHR_pv_prelight,off_r_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% [~,r_offave_pre_sbin] = F.binned_mean(s_rHR_pv_prelight,off_r_prelight,range);
% scatter(range_x, r_offave_pre_sbin,10,[0.9 0.525 0.198],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% yticks([-60 -30 0 15])
% xticks([0.2 0.4 0.6])
% xlim([0.05,0.7]);
% ylim([-60,15]);
% xlabel('\itS\rm^{rHRN}','position',[0.375 -75]);
% ylabel('\it\Delta\rm_r (°)','position',[-0.08 -22.5]);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'Fontsize',8);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on


% connection from lHRNs to HDNs at 0s
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 6.8 0.50 0.52]);

annotation('textbox',[1.7/8.5,0.585,0.1,0.1],'EdgeColor','none','String','Block 0')

block = 0;
index = fix(block*t_block/dt_W_record+1);
W_l = W_HR_HD_l(:,:,index);

imagesc(W_l,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

ylabel('HDN (°)','position',[-16 32]);
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

text(-1,-12,'0','Color','k','FontSize',7)
text(24,-12,'360','Color','k','FontSize',7)

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% connection from rHRNs to HDNs at 0s
subplot(12,16,1);
set(gca,'unit','inch','position',[2.0 6.8 0.50 0.52]);

W_r = W_HR_HD_r(:,:,index);
imagesc(W_r,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

text(-1,-12,'0','Color','k','FontSize',7)
text(24,-12,'360','Color','k','FontSize',7)

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% connection shift from lHRNs to HDNs at 0s
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 6.12 0.50 0.45]);

l_idx = F.neuron_indice(n_hr/2,0)*180/pi;
cs = lcs(:,index);
scatter(l_idx,cs,3,[0.13 0.745 0.43],'filled')
hold on

line_x = [0,360];
line_y = [0,0];
plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7')
text(270,-250,'360','Color','k','FontSize',7)
xlabel('lHRN (°)','position',[160 -280]);
ylabel('\it\psi \rm(°)','position',[-140 0]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'-180','','0','','180'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% connection shift from rHRNs to HDNs at 0s
subplot(12,16,1);
set(gca,'unit','inch','position',[2.0 6.12 0.50 0.45]);

r_idx = F.neuron_indice(n_hr/2,(2*pi/n_hr))*180/pi;
cs = rcs(:,index);
scatter(r_idx,cs,3,[0.9 0.525 0.198],'filled')
hold on

plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7)
text(270,-250,'360','Color','k','FontSize',7)
xlabel('rHRN (°)','position',[160 -280]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','','','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on



% connection from lHRNs to HDNs after block 1
subplot(12,16,1);
set(gca,'unit','inch','position',[2.85 6.8 0.50 0.52]);
annotation('textbox',[3.15/8.5,0.585,0.1,0.1],'EdgeColor','none','String','Block 1')

block = 1;
index = fix(block*t_block/dt_W_record+1);
W_l = W_HR_HD_l(:,:,index);
imagesc(W_l,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

text(-1,-12,'0','Color','k','FontSize',7)
text(24,-12,'360','Color','k','FontSize',7)
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% connection from rHRNs to HDNs after block 1
subplot(12,16,52);
set(gca,'unit','inch','position',[3.45 6.8 0.50 0.52]);

W_r = W_HR_HD_r(:,:,index);
imagesc(W_r,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
text(-1,-12,'0','Color','k','FontSize',7)
text(24,-12,'360','Color','k','FontSize',7)
set(gca,'Fontsize',8);
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'ydir','normal')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% connection shift from lHRNs to HDNs after block 1
subplot(12,16,1);
set(gca,'unit','inch','position',[2.85 6.12 0.50 0.45]);

cs = lcs(:,index);
scatter(l_idx,cs,3,[0.13 0.745 0.43],'filled')
hold on

line_x = [0,360];
line_y = [0,0];
plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7')
text(270,-250,'360','Color','k','FontSize',7)
xlabel('lHRN (°)','position',[160 -280]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'-180','','0','','180'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
box on
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% connection shift from rHRNs to HDNs after block 1
subplot(12,16,1);
set(gca,'unit','inch','position',[3.45 6.12 0.50 0.45]);

cs = rcs(:,index);
scatter(r_idx,cs,3,[0.9 0.525 0.198],'filled')
hold on

plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7)
text(270,-250,'360','Color','k','FontSize',7)
xlabel('rHRN (°)','position',[160 -280]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','','','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% connection from lHRNs to HDNs after block 8
subplot(12,16,53);
set(gca,'unit','inch','position',[4.3 6.8 0.5 0.52]);
annotation('textbox',[4.6/8.5,0.585,0.1,0.1],'EdgeColor','none','String','Block 8')

block = 8;
index = fix(block*t_block/dt_W_record+1);
W_l = W_HR_HD_l(:,:,index);
imagesc(W_l,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

text(-1,-12,'0','Color','k','FontSize',7)
text(24,-12,'360','Color','k','FontSize',7)
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% connection from rHRNs to HDNs after block 8
subplot(12,16,54);
set(gca,'unit','inch','position',[4.9 6.8 0.5 0.52]);

W_r = W_HR_HD_r(:,:,index);
imagesc(flipud(W_r),[0,0.3])
hold on

line_x = [1,32];
line_y = [64,1];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
text(-1,77,'0','Color','k','FontSize',7)
text(24,77,'360','Color','k','FontSize',7)
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar;
c.Position(1) = 5.4/8.5+0.01;
c.Position(2) = 0.618;
c.Position(3) = 0.015;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.3'})
set(gca,'Fontsize',8);
set(gca,'ydir','normal')
annotation('textbox',[5.4/8.5+0.004,0.585,0.1,0.1],'EdgeColor','none','String','\itW')


% connection shift from lHRNs to HDNs after block 8
subplot(12,16,1);
set(gca,'unit','inch','position',[4.3 6.12 0.5 0.45]);

cs = lcs(:,index);
scatter(l_idx,cs,3,[0.13 0.745 0.43],'filled')
hold on

line_x = [0,360];
line_y = [0,0];
plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7')
text(270,-250,'360','Color','k','FontSize',7)
xlabel('lHRN (°)','position',[160 -280]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'-180','','0','','180'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on
% connection shift from rHRNs to HDNs after block 8
subplot(12,16,1);
set(gca,'unit','inch','position',[4.9 6.12 0.5 0.45]);

cs = rcs(:,index);
scatter(r_idx,cs,3,[0.9 0.525 0.198],'filled')
hold on

plot(line_x,line_y,'Color',[0.3 0.3 0.3],'LineWidth',0.3);

text(-10,-250,'0','Color','k','FontSize',7)
text(270,-250,'360','Color','k','FontSize',7)
xlabel('rHRN (°)','position',[160 -280]);
yticks([-180 -90 0 90 180])
xticks([0 180 360])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','','','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
xlim([0,360]);
ylim([-180,180]);
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% 
% % connection shift across blocks
% subplot(12,16,1);
% set(gca,'unit','inch','position',[5.65 6.12 1.25 1.15]);
% 
% block_step = fix(t_block/dt_W_record);
block_indice = (0:1:8);
% 
% scatter(block_indice,lcs_ave(1:block_step:end),10,[0.13 0.745 0.43],'filled')
% hold on
% 
% e_l = errorbar(block_indice,lcs_ave(1:block_step:end),lcs_std(1:block_step:end),'Color',[0.13 0.745 0.43],'LineWidth',1);
% % set(e,'LineStyle','none');
% hold on
% 
% scatter(block_indice,rcs_ave(1:block_step:end),10,[0.9 0.525 0.198],'filled')
% hold on
% e_r = errorbar(block_indice,rcs_ave(1:block_step:end),rcs_std(1:block_step:end),'Color',[0.9 0.525 0.198],'LineWidth',1);
% % set(e,'LineStyle','none');
% 
% xlim([0,8]);
% ylim([-40,40]);
% xticks([0 2 4 6 8])
% yticks([-40 -20 0  20 40])
% set(gca,'YTickLabel',{'-40','-20','0','20','40'})
% set(gca,'XTickLabel',{'0','','4','','8'})
% xlabel('Block','position',[4 -52]);
% ylabel('\it\psi\rm_{CS} (°)','position',[-1.25 0]);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'Fontsize',8);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on


% Network performance in darkness
% representation of HDNs in pre-learning in darkness
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 4.95 4.0 0.5]);

imagesc(record_hd_0,[0,1])
set(gca,'ydir','normal')
hold on

scatter(record_t_0/dt_record,record_heading_0/360*64,3,[1 0 0],'filled')

xticks([2000/dt_record 2100/dt_record 2200/dt_record])
yticks([1 32 64])
set(gca,'YTickLabel',{'0','180','360'})
xlim([2000/dt_record,2200/dt_record]);
ylim([0,64]);
ylabel('HDN (°)','position',[(1986)/dt_record 32]);
set(gca,'XTick',[]);
yyaxis right
yticks([0 180 360])
ylim([0,360]);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
ylabel('\it\mu\rm_{mn} (°)','position',[2212/dt_record 180]);
set(gca,'ycolor',[1 0 0])

c = colorbar('horiz');
c.Position(1) = 5.4/8.5-0.12;
c.Position(2) = 0.5;
c.Position(3) = 0.12;
c.Position(4) = 0.009;
cticks_1 = ([0 1]);
set(c,'YTick',cticks_1)
set(gca,'Fontsize',8);
annotation('textbox',[5.4/8.5-0.17,0.42,0.1,0.1],'EdgeColor','none','String','\itS\rm_{HDN}')



% error of representation of HDNs in pre-learning in darkness
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 4.5 4.0 0.3]);

plot(record_t_0, err_cum_pre,'k.','Markersize',1.2)

xlim([2000,2200]);
ylim([-180,180]);
xticks([2000 2050 2100 2150 2200])
yticks([-180 0 180])
set(gca,'XTickLabel',{'2000','','2100','','2200'})
xlabel('Time (s)','position',[2100 -400]);
ylabel('\itd\rm_{mn} (°)','position',[1986 0]);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on
% representation of HDNs in block 8 in darkness
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 3.6 4.0 0.5]);

yyaxis left
imagesc(record_hd,[0,1])
hold on

yticks([1 32 64])
set(gca,'YTickLabel',{'0','180','360'})
ylabel('HDN (°)','position',[1948600 32]);
set(gca,'ycolor',[0 0 0])
set(gca,'ydir','normal')

yyaxis right
scatter(record_t/dt_record,record_heading,3,[1 0 0],'filled')

xticks([1950000 1955000 1960000 1965000 1970000])
yticks([0 180 360])
set(gca,'XTick',[]);
ylabel('\it\mu\rm_{mn} (°)','position',[1971200 180]);
set(gca,'XTickLabel',{'','','','',''})
set(gca,'ycolor',[1 0 0]);
set(gca,'ticklength',[0.02 0.025]);
xlim([1950000,1970000]);
ylim([0,360]);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

% error of representation of HDNs in block 8 in darkness
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 3.15 4.0 0.3]);

plot(record_t, err_cum,'k.','Markersize',1.2)

xlim([19500,19700]);
ylim([-180,180]);
xticks([19500 19550 19600 19650 19700])
yticks([-180 0 180])
set(gca,'XTickLabel',{'19500','','19600','','19700'})
xlabel('Time (s)','position',[19600 -400]);
ylabel('\itd\rm_{mn} (°)','position',[19486 0]);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

% Tracing accuracy in darkness of block 8
subplot(12,16,1);
% set(gca,'unit','inch','position',[5.65 4.5 1.25 1]);
set(gca,'unit','inch','position',[1.4 1.45 1.25 1.25]);

block_idx = 8;
scatter(v_dark(block_idx,:), v_pva_dark(block_idx,:),1,[0.75 0.75 0.75],'filled')
hold on

range_step = 25;
range = (-200:range_step:200);
range_x = range(1:1:end-1)+range_step/2;
v_pva_dark_mean = F.binned_v_cal(v_dark,v_pva_dark,range,block_num);
scatter(range_x, v_pva_dark_mean(block_idx,:),15,[0.49,0.28 0.56],'filled')
hold on

line_x = [-200,200];
line_y = [-200,200];
% plot(line_x,line_y,'--','Color',[0 0 0],'LineWidth',1.5);
% hold on

plot(line_x,(k_dark(block_idx)*line_x+b_dark(block_idx)),'Color',[0.49,0.28 0.56],'LineWidth',1.5);
annotation('textbox',[0.17,0.22-0.05/11,0.20,0.008],'EdgeColor','none','String',['\itk\rm_{mn} = ',num2str(k_dark(block_idx),'%.3f')])

xlim([-200,200]);
ylim([-200,200]);
yticks([-200 200])
yticks([-200 -100 0 100 200])
xticks([-200 -100 0 100 200])
set(gca,'XTickLabel',{'-200','','0','','200'})
set(gca,'YTickLabel',{'-200','','0','','200'})
set(gca,'XTickLabelRotation',0);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
xlabel('\itv\rm_{mn} (°/s)','position',[0,-270]);
ylabel('\itv\rm_{PVA}^{HDN} (°/s)','position',[-260,0]);
set(gca,'Fontsize',8);



% Tracing accuracy across blocks
subplot(12,16,1);
% set(gca,'unit','inch','position',[5.65 3.15 1.25 0.9]);
set(gca,'unit','inch','position',[3.3 1.45 2.1 1.25]);

k_light_total = [k_prelight;k_light];
k_dark_total = [k_predark;k_dark];
scatter(block_indice,k_light_total,15,[0,0.447 0.741],'o','filled')
hold on

scatter(block_indice,k_dark_total,15,[0.49,0.28 0.56],'d','filled')

xlim([0,8]);
ylim([-0.001,1]);
xticks([0,2,4,6,8])
yticks([0 0.25 0.5 0.75 1])
set(gca,'YTickLabel',{'0','','0.5','','1'})
set(gca,'XTickLabel',{'0','2','4','6','8'})
xlabel('Block','position',[4 -0.2]);
ylabel('\itk','position',[-0.75 0.5]);
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on

annotation('textbox',[0.39,0.235-0.05/11,0.03,0.008],'EdgeColor','none','String',['\itk\rm_{cue}'])
annotation('textbox',[0.39,0.165-0.05/11,0.03,0.008],'EdgeColor','none','String',['\itk\rm_{mn}'])


subplot(13,5,1);
set(gca,'unit','inch','position',[1.4 8.35 1.02*2.2 0.72*2.2]);
plastic = imread('Setup-1-2.png');
imshow(plastic)


subplot(13,5,16);
set(gca,'unit','inch','position',[0.95 7.6 1.33*2.6 0.24*2.6]);
simulation = imread('Setup-2-2.png');
imshow(simulation)
% 
% 
% 
% subplot(13,5,65);
% set(gca,'unit','inch','position',[2.4 1.57 2.52*1.5 0.78*1.5]);
% c_representation = imread('change_of_representation.png');
% imshow(c_representation )



label_a = annotation('textbox',[0.13,0.875,0.2,0.05],'EdgeColor','none','String','a');
label_a.FontSize = 11;
label_a.FontWeight ='bold';
label_b = annotation('textbox',[0.13,0.695,0.2,0.05],'EdgeColor','none','String','b');
label_b.FontSize = 11;
label_b.FontWeight = 'bold';
label_c = annotation('textbox',[0.465,0.875,0.2,0.05],'EdgeColor','none','String','c');
label_c.FontSize = 11;
label_c.FontWeight ='bold';
% label_c = annotation('textbox',[0.645,0.875,0.2,0.05],'EdgeColor','none','String','D');
% label_c.FontSize = 11;
% label_c.FontWeight ='bold';
label_d = annotation('textbox',[0.13,0.64,0.2,0.05],'EdgeColor','none','String','d');
label_d.FontSize = 11;
label_d.FontWeight = 'bold';
% label_e = annotation('textbox',[0.62,0.64,0.2,0.05],'EdgeColor','none','String','F');
% label_e.FontSize = 11;
% label_e.FontWeight = 'bold';
label_f = annotation('textbox',[0.13,0.48-0.005,0.2,0.05],'EdgeColor','none','String','e');
label_f.FontSize = 11;
label_f.FontWeight ='bold';
label_f = annotation('textbox',[0.13,0.35-0.005,0.2,0.05],'EdgeColor','none','String','f');
label_f.FontSize = 11;
label_f.FontWeight ='bold';
label_g = annotation('textbox',[0.13,0.23-0.005-0.05/11,0.2,0.05],'EdgeColor','none','String','g');
label_g.FontSize = 11;
label_g.FontWeight = 'bold';
label_h = annotation('textbox',[0.34,0.23-0.005-0.05/11,0.2,0.05],'EdgeColor','none','String','h');
label_h.FontSize = 11;
label_h.FontWeight = 'bold';
% label_i = annotation('textbox',[0.28,0.205,0.2,0.05],'EdgeColor','none','String','I');
% label_i.FontSize = 11;
% label_i.FontWeight = 'bold';

set(gcf,'PaperUnits','inches',...
        'PaperSize',[8.5 11],...
        'PaperPosition',[0 0 8.5 11],...
        'PaperPositionMode','manual');
exportgraphics(gcf, 'figure_2.pdf', 'ContentType', 'vector');
% print('figure_2.png', '-dpng', '-r1200');
%print('figure_2.pdf', '-dpdf', '-r300');
%print('myfigure_300dpi-2.png', '-dpng','-painters', '-r300');
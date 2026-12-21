run('parameters.m')

%%% import function
F = function_3();


%%


%%%
%%%  Analysis for reversed visual cue
%%%
env = 'reversed visual cue';

pre_record_name = ['record_pre_learning_',env,'.mat'];
if strcmpi(pla_type_HR_HD, 'Sigmoid')

    record_name = ['record_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_',env,'.mat'];

elseif strcmpi(pla_type_HR_HD, 'linear')

    record_name = ['record_lin_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_lin_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_lin_',env,'.mat'];

end



%%% load data

if exist(pre_record_name,"file")
    load(pre_record_name);
else
    fprintf('\nLoss file %s\n',pre_record_name);
end

if exist(record_name,"file")
    load(record_name);
else
    fprintf('\nLoss file %s\n',record_name);
end

if exist(W_HR_HD_record_name,"file")
    load(W_HR_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_HR_HD_record_name);
end

if exist(W_R_HD_record_name,"file")
    load(W_R_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_R_HD_record_name);
end



%%%
%%% Data analysis for reversed visual cue
%%%


%%% Pre learning

%%% Error calculation

% seperate HRN to lHRNs and rHRNs
lhr_0_pre = record_hr_0(2:2:64,:);
lhr_pre =circshift(lhr_0_pre,[1,0]);
% index 64 is in the first group

rhr_pre = record_hr_0(1:2:63,:);

% Population vector of HDNs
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

% mean and std of l-offset with visual cue in velocity bins (-180:45:180);
[l_offstd_prelight_vbin1,l_offave_prelight_vbin1] = F.binned_mean(v_prelight,off_l_prelight,range_v_off);

% mean and std of r-offset with visual cue in velocity bins (-180:45:180);
[r_offstd_prelight_vbin1,r_offave_prelight_vbin1] = F.binned_mean(v_prelight,off_r_prelight,range_v_off);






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
[v_prelight_2,v_predark_2] = F.changing_rate_calculate(record_heading_a_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);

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



%%% connection shift
% connection shift of each lHRN/ rHRN
lcs = F.connection_shift(W_HR_HD_l,n_hd,(2*pi/n_hd),n_hr/2, 0,'row');
rcs = F.connection_shift(W_HR_HD_r,n_hd,(2*pi/n_hd),n_hr/2, (2*pi/n_hr),'row');
Rcs = F.connection_shift(-W_R_HD_record,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');

% mean and std of connection shifts between all lHRNs\rHRNs
lcs_ave = mean(lcs);
lcs_std = std(lcs);

rcs_ave = mean(rcs);
rcs_std = std(rcs);

Rcs_ave = mean(Rcs);
Rcs_std= std(Rcs);




% Population vector of HDNs, lHRNs and rHRNs
hd_pv = F.popuation_vector(record_hd,n_hd,(2*pi/n_hd),'row');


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
[v_light,v_dark] = F.changing_rate_calculate(record_heading_a,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);

% the changing rate of heading representation
[v_pva_light,v_pva_dark] = F.changing_rate_calculate(hd_pv,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);


% linear fitting
[k_light,b_light,r2_light] = F.linear_fitting(v_light,v_pva_light,-100,100,block_num);
[k_dark,b_dark,r2_dark] = F.linear_fitting(v_dark,v_pva_dark,-100,100,block_num);





%%% Print Data analysis


fprintf('\nData calculation of environment with reversed visual cue:\n');

%%% Pre-learning

fprintf('\nPre-learning,\n');

fprintf('With visual cue\n');
fprintf('E = %.2f %c %.2f\n', err_sw_prelight(1),char(177),err_sw_std_prelight(1));
fprintf('k = %.2f, R%c = %.2f\n', k_prelight(1),char(178),r2_prelight(1));


% offset between HRNs and HDNs
fprintf('when v %c (135°/s,180°/s](CCW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(end),char(177),l_offstd_prelight_vbin1(end));
fprintf('%cR = %.2f %c %.2f\n', char(916),r_offave_prelight_vbin1(end),char(177),r_offstd_prelight_vbin1(end));
fprintf('when v %c (-180°/s,-135°/s](CW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(1),char(177),l_offstd_prelight_vbin1(1));
fprintf('%cR  = %.2f %c %.2f\n',char(916), r_offave_prelight_vbin1(1),char(177),r_offstd_prelight_vbin1(1));



fprintf('Darkness\n');
fprintf('E = %.2f %c %.2f\n', err_sw_predark(1),char(177),err_sw_std_predark(1));
fprintf('k = %.2f, R%c = %.2f\n', k_predark(1),char(178),r2_predark(1));


%%% Learning

fprintf('\nLearning,\n');

for i  = 1:1:block_num

    j = fix(t_block*i/dt_W_record)+1;


    fprintf(['\nBlock',num2str(i),'\n']);

    fprintf('Conection Shift\n');
    fprintf('lCS = %.2f %c %.2f\n', lcs_ave(j),char(177),lcs_std(j));
    fprintf('rCS = %.2f %c %.2f\n', rcs_ave(j),char(177),rcs_std(j));
    fprintf('RCS = %.2f %c %.2f\n', Rcs_ave(j),char(177),Rcs_std(j));

    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_light(i),char(177),err_sw_std_light(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_light(i),char(178),r2_light(i));

    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_dark(i),char(177),err_sw_std_dark(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_dark(i),char(178),r2_dark(i));

end




%

%%%
%%% Figure for reversed visual cue
%%%

figure('Renderer', 'painters')
set(gcf,'unit','inch','position',[1 -1 8.5 11]);


% representation of HDNs in pre-learnig phase
subplot(12,16,1);
set(gca,'unit','inch','position',[3.7 8.8 3.9 0.8]);

imagesc(record_hd_0,[0,1])
set(gca,'ydir','normal')
hold on

% scatter(record_t_0/dt_record,-record_heading_a_0/360*64+64,3,[1 0 0],'filled')
% scatter(record_t_0/dt_record,record_heading_a_0/360*64,3,[0 0 1],'filled')
% 确保数据是列向量
x = record_t_0/dt_record(:);
y1 = -record_heading_a_0(:)/360*64+64;
y2 = record_heading_a_0(:)/360*64;

% 改进的插入NaN函数，处理行/列向量
function [y_new, x_new] = insertNaNAtJumps(y, x, jump_idx)
    % 确保是列向量
    y = y(:);
    x = x(:);
    
    y_new = y;
    x_new = x;
    
    % 从后往前插入NaN
    for i = length(jump_idx):-1:1
        idx = jump_idx(i);
        y_new = [y_new(1:idx); NaN; y_new(idx+1:end)];
        x_new = [x_new(1:idx); NaN; x_new(idx+1:end)];
    end
end

% 查找跳变点
threshold = 32;
jump_idx1 = find(abs(diff(y1)) > threshold);
jump_idx2 = find(abs(diff(y2)) > threshold);

% 处理数据
[y1_processed, x1_processed] = insertNaNAtJumps(y1, x, jump_idx1);
[y2_processed, x2_processed] = insertNaNAtJumps(y2, x, jump_idx2);

% 绘制
plot(x1_processed, y1_processed, 'r-', 'LineWidth', 1.5);
hold on;
plot(x2_processed, y2_processed, 'g-', 'LineWidth', 1.5);
xlim([200/dt_record,300/dt_record]);
ylim([0,64]);
xticks([200/dt_record 250/dt_record 300/dt_record])
yticks([1 32 64])
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'XTickLabel',{'200','250','300'})
ylabel('HDN (°)','position',[193/dt_record 32]);
xlabel('Time (s)','position',[250/dt_record -15]);

yyaxis right
yticks([0 180 360])
ylim([0,360]);
% ylabel('360 - \it\mu\rm_{mn} (°)','position',[307/dt_record 180]);
ylabel('\mu (°)','position',[307/dt_record 180]);
annotation('textbox',[7.6/8.5,8.75/11+0.01-0.083,0.1,0.1],'EdgeColor','none','FontSize',8,'String','\it\mu\rm_{cue}','Color',[1 0 0])
annotation('textbox',[7.6/8.5,9.3/11+0.01-0.083,0.1,0.1],'EdgeColor','none','FontSize',8,'String','\it\mu\rm_{mn}','Color',[0 1 0])
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'ycolor',[1 0 0])

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar('horiz');
c.Position(1) = 7.6/8.5-0.1;
c.Position(2) = 9.6/11+0.01;
c.Position(3) = 0.1;
c.Position(4) = 0.009;
cticks_1 = ([0 1]);
set(c,'YTick',cticks_1)
set(gca,'Fontsize',8);
annotation('textbox',[7.2/8.5-0.1,9.6/11+0.01-0.083,0.1,0.1],'EdgeColor','none','FontSize',8,'String','\itS\rm_{HDN}')




% % offset between lHRNs and HDNs vaires with neuron activity of lHR at
% % PVA-estimated direction
% subplot(12,16,1);
% set(gca,'unit','inch','position',[6.5 8.8 0.5 0.8]);
% 
% scatter(s_lHR_pv_prelight,off_l_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% range_step = 0.01;
% range_x_0 = (0:range_step:max(s_lHR_pv_prelight));
% range_x = range_x_0(1:1:end-1)+range_step/2;
% [~,l_offave_pre_sbin] = F.binned_mean(s_lHR_pv_prelight,off_l_prelight,range_x_0);
% scatter(range_x, l_offave_pre_sbin,10,[0.13 0.745 0.43],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% yticks([-60 -30 0 15])
% xticks([0 0.3 0.6])
% xlim([0,0.7]);
% ylim([-60,15]);
% 
% xlabel('\itS\rm^{lHRN}','position',[0.375 -75]);
% ylabel('\it\Delta\rm_l (°)','position',[-0.25 -22.5]);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'XTickLabelRotation',0);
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
% set(gca,'unit','inch','position',[7.1 8.8 0.5 0.8]);
% yyaxis right
% 
% scatter(s_rHR_pv_prelight,off_r_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% [~,r_offave_pre_sbin] = F.binned_mean(s_rHR_pv_prelight,off_r_prelight,range_x_0);
% scatter(range_x, r_offave_pre_sbin,10,[0.9 0.525 0.198],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% yticks([-15 0 30 60])
% xticks([0 0.3 0.6])
% xlim([0.0,0.7]);
% ylim([-15,60]);
% 
% xlabel('\itS\rm^{rHRN}','position',[0.375 -0.21]);
% ylabel('\it\Delta\rm_r (°)','position',[0.95 22.5]);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'XTickLabelRotation',0);
% set(gca,'Fontsize',8);
% yyaxis left
% set(gca,'YTick',[]);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% changing of W_HR_HD from single lHRN
subplot(12,16,1);
set(gca,'unit','inch','position',[3.7 7.9 2.0 0.4]);

W_HR_HD_l_select = squeeze(W_HR_HD_l(:,16,1:10:401));
imagesc(W_HR_HD_l_select,[0,0.3])
hold on

line_x = [0,(size(W_HR_HD_l_select,2)+1)];
line_y = [32.5,32.5];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

ylabel('HDN (°)','position',[-5.5 32.5]);
xticks([0.5 6 11.5 16 21.5 26 31.5 36 41.5])
yticks([0.5 32.5 64.5])
set(gca,'XTickLabel',{'','','','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% changing of W_HR_HD from single rHRN
subplot(12,16,1);
set(gca,'unit','inch','position',[3.7 7.4 2.0 0.4]);

W_HR_HD_r_select = squeeze(W_HR_HD_r(:,16,1:10:401));
imagesc(W_HR_HD_r_select,[0,0.3])
hold on

line_x = [0,(size(W_HR_HD_l_select,2)+1)];
line_y = [32.5,32.5];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

xlabel('Block','position',[21.5 -20]);
ylabel('HDN (°)','position',[-5.5 32.5]);
xticks([0.5 6 11.5 16 21.5 26 31.5 36 41.5])
yticks([0.5 32.5 64.5])
set(gca,'XTickLabel',{'0','','','','4','','','','8'})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
set(gca,'ydir','normal')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar;
c.Position(1) = 0.655+0.2/8.5;
c.Position(2) = 0.72;
c.Position(3) = 0.015;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.3'})
annotation('textbox',[0.649+0.2/8.5,0.676,0.1,0.1],'EdgeColor','none','FontSize',8,'String','\itW')





% Connection shift varies with blocks
subplot(12,16,1);
set(gca,'unit','inch','position',[6.5 7.4 1.1 0.9]);

block_step = fix(t_block/dt_W_record);
block_indice = (0:1:8);
scatter(block_indice,lcs_ave(1:block_step:end),10,[0.13 0.745 0.43],'filled')
hold on

e_l = errorbar(block_indice,lcs_ave(1:block_step:end),lcs_std(1:block_step:end),'Color',[0.13 0.745 0.43],'LineWidth',1);
% set(e_l,'LineStyle','none');
hold on

scatter(block_indice,rcs_ave(1:block_step:end),10,[0.9 0.525 0.198],'filled')
hold on
e_r = errorbar(block_indice,rcs_ave(1:block_step:end),rcs_std(1:block_step:end),'Color',[0.9 0.525 0.198],'LineWidth',1);
% set(e_r,'LineStyle','none');
hold on

scatter(block_indice,Rcs_ave(1:block_step:end),10,[0,0.447 0.741],'filled')
hold on
e_R = errorbar(block_indice,Rcs_ave(1:block_step:end),Rcs_std(1:block_step:end),'Color',[0,0.447 0.741],'LineWidth',1);
% set(e_r,'LineStyle','none');
hold on

line_x = [0,10];
line_y = [0,0];
plot(line_x,line_y,'--','Color',[0.5 0.5 0.5],'LineWidth',1.5);

xlabel('Block','position',[4 -170]);
ylabel('\it\psi\rm (°)','position',[-1.8 -50], 'FontSize', 10);
xlim([0,8]);
ylim([-140,40]);
xticks([0 2 4 6 8])
yticks([-120 -80 -40 0  40])
set(gca,'YTickLabel',{'-120','-80','-40','0','40'})
set(gca,'XTickLabel',{'0','','4','','8'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on
annotation('textbox',[7.6/8.5+0.005,0.635,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{l}','Color', [0.13 0.745 0.43])
annotation('textbox',[7.6/8.5+0.005,0.66,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{r}','Color', [0.9 0.525 0.198])
annotation('textbox',[7.6/8.5+0.005,0.59,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{R}','Color', [0,0.447 0.741])


% simulations in complex environments
subplot(12,16,1);
set(gca,'unit','inch','position',[0.4 9 4.09*0.7 0.83*0.7]);
simulation = imread('Setup-1-3.png');
imshow(simulation)


% connection changing in environment with reversed visual cue
subplot(12,16,1);
set(gca,'unit','inch','position',[0.56 7.2 3.08*0.75 2.1*0.75]);
plastic = imread('Setup-2-5.png');
imshow(plastic)


%%

% 
% %%% Labels
% 
% label_a = annotation('textbox',[0.06,0.83,0.2,0.05],'EdgeColor','none','String','A');
% label_a.FontSize = 11;
% label_a.FontWeight ='bold';
% label_b = annotation('textbox',[0.06,0.735,0.2,0.05],'EdgeColor','none','String','B');
% label_b.FontSize = 11;
% label_b.FontWeight ='bold';
% label_c = annotation('textbox',[0.385,0.83,0.2,0.05],'EdgeColor','none','String','C');
% label_c.FontSize = 11;
% label_c.FontWeight ='bold';
% label_d = annotation('textbox',[0.713,0.83,0.2,0.05],'EdgeColor','none','String','D');
% label_d.FontSize = 11;
% label_d.FontWeight ='bold';
% label_e = annotation('textbox',[0.385,0.725,0.2,0.05],'EdgeColor','none','String','E');
% label_e.FontSize = 11;
% label_e.FontWeight ='bold';
% label_f = annotation('textbox',[0.713,0.725,0.2,0.05],'EdgeColor','none','String','F');
% label_f.FontSize = 11;
% label_f.FontWeight ='bold';
% 



%%


%%%
%%%  Analysis for turning disable
%%%
env = 'turning disable';

pre_record_name = ['record_pre_learning_',env,'.mat'];
if strcmpi(pla_type_HR_HD, 'Sigmoid')

    record_name = ['record_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_',env,'.mat'];

elseif strcmpi(pla_type_HR_HD, 'linear')

    record_name = ['record_lin_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_lin_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_lin',env,'.mat'];

end



% load data

if exist(pre_record_name,"file")
    load(pre_record_name);
else
    fprintf('\nLoss file %s\n',pre_record_name);
end

if exist(record_name,"file")
    load(record_name);
else
    fprintf('\nLoss file %s\n',record_name);
end

if exist(W_HR_HD_record_name,"file")
    load(W_HR_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_HR_HD_record_name);
end

if exist(W_R_HD_record_name,"file")
    load(W_R_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_R_HD_record_name);
end




%%%
%%% Data analysis for turning disable
%%%


%%% Pre learning

%%% Error calculation

% seperate HRN to lHRNs and rHRNs
lhr_0_pre = record_hr_0(2:2:64,:);
lhr_pre =circshift(lhr_0_pre,[1,0]);
% index 64 is in the first group

rhr_pre = record_hr_0(1:2:63,:);

% Population vector of HDNs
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


% linear fitting in CW and CCW groups
[kl_prelight,bl_prelight,r2l_prelight] = F.linear_fitting(v_prelight_2,v_pva_prelight,0,100,1);
[kr_prelight,br_prelight,r2r_prelight] = F.linear_fitting(v_prelight_2,v_pva_prelight,-100,0,1);
[kl_predark,bl_predark,r2l_predark] = F.linear_fitting(v_predark_2,v_pva_predark,0,100,1);
[kr_predark,br_predark,r2r_predark] = F.linear_fitting(v_predark_2,v_pva_predark,-100,0,1);






%%%
%%% Learning
%%%


% seperate HRN to lHRNs and rHRNs
W_HR_HD_r = W_HR_HD_record(:,1:2:63,:);
W_HR_HD_l_0 = W_HR_HD_record(:,2:2:64,:);
W_HR_HD_l = circshift(W_HR_HD_l_0,[0,1,0]);



%%% connection shift
% connection shift of each lHRN/ rHRN
lcs = F.connection_shift(W_HR_HD_l,n_hd,(2*pi/n_hd),n_hr/2, 0,'row');
rcs = F.connection_shift(W_HR_HD_r,n_hd,(2*pi/n_hd),n_hr/2, (2*pi/n_hr),'row');
Rcs = F.connection_shift(-W_R_HD_record,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');

% mean and std of connection shifts between all lHRNs\rHRNs
lcs_ave = mean(lcs);
lcs_std = std(lcs);

rcs_ave = mean(rcs);
rcs_std = std(rcs);

Rcs_ave = mean(Rcs);
Rcs_std= std(Rcs);





% Population vector of HDNs, lHRNs and rHRNs
hd_pv = F.popuation_vector(record_hd,n_hd,(2*pi/n_hd),'row');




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


% linear fitting in CW and CCW groups
[kl_light,bl_light,r2l_light] = F.linear_fitting(v_light,v_pva_light,0,100,block_num);
[kr_light,br_light,r2r_light] = F.linear_fitting(v_light,v_pva_light,-100,0,block_num);
[kl_dark,bl_dark,r2l_dark] = F.linear_fitting(v_dark,v_pva_dark,0,100,block_num);
[kr_dark,br_dark,r2r_dark] = F.linear_fitting(v_dark,v_pva_dark,-100,0,block_num);




%%% Print Data analysis


fprintf('\nData calculation of environment turning disable:\n');

% Pre learning
fprintf('\nPre-learning,\n');

fprintf('With visual cue\n');
fprintf('E = %.2f %c %.2f\n', err_sw_prelight(1),char(177),err_sw_std_prelight(1));
fprintf('kl = %.2f, R%c = %.2f\n', kl_prelight(1),char(178),r2l_prelight(1));
fprintf('kr = %.2f, R%c = %.2f\n', kr_prelight(1),char(178),r2r_prelight(1));

% offset
fprintf('when v %c (135°/s,180°/s](CCW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(end),char(177),l_offstd_prelight_vbin1(end));
fprintf('%cR = %.2f %c %.2f\n', char(916),r_offave_prelight_vbin1(end),char(177),r_offstd_prelight_vbin1(end));
fprintf('when v %c (-180°/s,-135°/s](CW):\n%cL = %.2f %c %.2f\n', char(8712),char(916),l_offave_prelight_vbin1(1),char(177),l_offstd_prelight_vbin1(1));
fprintf('%cR  = %.2f %c %.2f\n',char(916), r_offave_prelight_vbin1(1),char(177),r_offstd_prelight_vbin1(1));

fprintf('Darkness\n');
fprintf('E = %.2f %c %.2f\n', err_sw_predark(1),char(177),err_sw_std_predark(1));
fprintf('kl = %.2f, R%c = %.2f\n', kl_predark(1),char(178),r2l_predark(1));
fprintf('kr = %.2f, R%c = %.2f\n', kr_predark(1),char(178),r2r_predark(1));


% Learning
fprintf('\nLearning,\n');

for i  = 1:1:block_num

    j = fix(t_block*i/dt_W_record)+1;


    fprintf(['\nBlock',num2str(i),'\n']);

    fprintf('Conection Shift\n');
    fprintf('lCS = %.2f %c %.2f\n', lcs_ave(j),char(177),lcs_std(j));
    fprintf('rCS = %.2f %c %.2f\n', rcs_ave(j),char(177),rcs_std(j));
    fprintf('RCS = %.2f %c %.2f\n', Rcs_ave(j),char(177),Rcs_std(j));

    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_light(i),char(177),err_sw_std_light(i));
    fprintf('kl = %.2f, R%c = %.2f\n', kl_light(i),char(178),r2l_light(i));
    fprintf('kr = %.2f, R%c = %.2f\n', kr_light(i),char(178),r2r_light(i));

    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_dark(i),char(177),err_sw_std_dark(i));
    fprintf('kl = %.2f, R%c = %.2f\n', kl_dark(i),char(178),r2l_dark(i));
    fprintf('kr = %.2f, R%c = %.2f\n', kr_dark(i),char(178),r2r_dark(i));

end

%%



%%%
%%% Figure for turning disable
%%%


% figure(3)
% set(gcf,'unit','inch','position',[1 -1 8.5 11]);



% % offset between lHRNs and HDNs vaires with neuron activity of lHR at
% % PVA-estimated direction
% subplot(12,16,65);
% set(gca,'unit','inch','position',[3.35 5.9 0.5 0.9]);
% 
% scatter(s_lHR_pv_prelight,off_l_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% range_step = 0.01;
% range_x_0 = (0:range_step:max(s_lHR_pv_prelight));
% range_x = range_x_0(1:1:end-1)+range_step/2;
% [~,l_offave_pre_sbin] = F.binned_mean(s_lHR_pv_prelight,off_l_prelight,range_x_0);
% scatter(range_x, l_offave_pre_sbin,10,[0.13 0.745 0.43],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% 
% xlabel('\itS\rm^{lHRN}','position',[0.375 -30]);
% ylabel('\it\Delta\rm_l (°)','position',[-0.12 22.5]);
% yticks([-60 0 30 60])
% xticks([0.2 0.4 0.6])
% xlim([0.05,0.7]);
% ylim([-15,60]);
% set(gca,'XTickLabel',{'0.2','','0.6'})
% set(gca,'XTickLabelRotation',0);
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
% 
% % offset between lHRNs and HDNs vaires with neuron activity of lHR at
% % PVA-estimated direction
% subplot(12,16,65);
% set(gca,'unit','inch','position',[3.9 5.9 0.5 0.9]);
% 
% yyaxis right
% scatter(s_rHR_pv_prelight,off_r_prelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% [~,r_offave_pre_sbin] = F.binned_mean(s_rHR_pv_prelight,off_r_prelight,range_x_0);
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
% set(gca,'XTickLabelRotation',0);
% xlabel('\itS\rm^{rHRN}','position',[0.375 -0.2]);
% ylabel('\it\Delta\rm_r (°)','position',[0.95 -22.5]);
% set(gca,'XTickLabel',{'0.2','','0.6'})
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'Fontsize',8);
% yyaxis left
% set(gca,'YTick',[]);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% Connection shift varies with simulation blocks
subplot(12,16,65);
set(gca,'unit','inch','position',[3.7 5.9 1 0.9]);

block_step = fix(t_block/dt_W_record);
block_indice = (0:1:8);

scatter(block_indice,lcs_ave(1:block_step:end),10,[0.13 0.745 0.43],'filled')
hold on

e_l = errorbar(block_indice,lcs_ave(1:block_step:end),lcs_std(1:block_step:end),'Color',[0.13 0.745 0.43],'LineWidth',1);
% set(e,'LineStyle','none');
hold on

scatter(block_indice,rcs_ave(1:block_step:end),10,[0.9 0.525 0.198],'filled')
hold on
e_r = errorbar(block_indice,rcs_ave(1:block_step:end),rcs_std(1:block_step:end),'Color',[0.9 0.525 0.198],'LineWidth',1);
% set(e,'LineStyle','none');

hold on

scatter(block_indice,Rcs_ave(1:block_step:end),10,[0,0.447 0.741],'filled')
hold on
e_R = errorbar(block_indice,Rcs_ave(1:block_step:end),Rcs_std(1:block_step:end),'Color',[0,0.447 0.741],'LineWidth',1);
% set(e_r,'LineStyle','none');
hold on

line_x = [0,10];
line_y = [0,0];
plot(line_x,line_y,'--','Color',[0.5 0.5 0.5],'LineWidth',1.5);

xlim([0,8]);
ylim([-140,40]);
xticks([0 2 4 6 8])
yticks([-120 -80 -40 0 40])
set(gca,'YTickLabel',{'-120','-80','-40','0','40'})
set(gca,'XTickLabel',{'0','','4','','8'})
xlabel('Block','position',[4 -178]);
ylabel('\it\psi\rm (°)','position',[-2.1 -50], 'FontSize', 10);
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on


annotation('textbox',[4.7/8.5+0.005,0.515,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{l}','Color', [0.13 0.745 0.43])
annotation('textbox',[4.7/8.5+0.005,0.50,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{r}','Color', [0.9 0.525 0.198])
annotation('textbox',[4.7/8.5+0.005,0.45,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{R}','Color', [0,0.447 0.741])



% the initial and end W_HR_HD from a single lHRN
subplot(12,16,65);
set(gca,'unit','inch','position',[5.4 6.4 2.2 0.4]);

hd_indice = F.neuron_indice(n_hd,2*pi/n_hd)*180/pi;
lhr_indice = F.neuron_indice(n_hr/2,0)*180/pi;
l_distance = F.change_range(hd_indice-lhr_indice(16),-180,180,360);


scatter(l_distance , (squeeze(W_HR_HD_l(:,16,1)))', 10,[0.5 0.5 0.5],'filled','MarkerFaceAlpha',0.5,'MarkerEdgeAlpha',0.5)
hold on

scatter(l_distance , (squeeze(W_HR_HD_l(:,16,end)))', 7,[0.13 0.745 0.23],'filled','MarkerFaceAlpha',1,'MarkerEdgeAlpha',1)
hold on

line_x = [0,0];
line_y = [0,0.5];
plot(line_x,line_y,'--','Color',[0 0 0 1],'LineWidth',0.5);



ylabel('\itW','position',[-220 0.15]);
xlim([-180,180]);
ylim([0,0.33]);
xticks([-180 -90 0 90 180])
yticks([0 0.1 0.2 0.3])
set(gca,'YTickLabel',{'0','','','0.3'})
set(gca,'XTickLabel',{'','','','',''});
set(gca,'XTickLabelRotation',0);
set(gca,'tickdir','out');
set(gca,'ticklength',[0.02 0.0]);
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% the initial and end W_HR_HD from a single rHRN
subplot(12,16,65);
set(gca,'unit','inch','position',[5.4 5.9 2.2 0.4]);

rhr_indice = F.neuron_indice(n_hr/2,2*pi/n_hr)*180/pi;
r_distance = F.change_range(hd_indice-rhr_indice(16),-180,180,360);

scatter(r_distance , (squeeze(W_HR_HD_r(:,16,1)))', 10,[0.5 0.5 0.5],'filled','MarkerFaceAlpha',0.5,'MarkerEdgeAlpha',0.5)
hold on

scatter(r_distance , (squeeze(W_HR_HD_r(:,16,end)))', 5,[0.9 0.525 0.198],'filled','MarkerFaceAlpha',1,'MarkerEdgeAlpha',1)
hold on

plot(line_x,line_y,'--','Color',[0 0 0 1],'LineWidth',0.5);

xlabel('\it\theta\rm^{HDN} - \it\theta\rm^{HRN} (°)','position',[0 -0.15]);
ylabel('\itW','position',[-220 0.15]);
xlim([-180,180]);
ylim([0,0.33]);
xticks([-180 -90 0 90 180])
yticks([0 0.1 0.2 0.3])
set(gca,'XTickLabelRotation',0);
set(gca,'YTickLabel',{'0','','','0.3'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% connection changing in the turning disable case
subplot(12,16,65);
set(gca,'unit','inch','position',[0.56 5.5 3.08*0.75 2.1*0.75]);
plastic = imread('Setup-3-5.png');
imshow(plastic)
%%

%%% Labels
% 
% label_g = annotation('textbox',[0.06,0.58,0.2,0.05],'EdgeColor','none','String','G');
% label_g.FontSize = 11;
% label_g.FontWeight ='bold';
% label_h = annotation('textbox',[0.355,0.58,0.2,0.05],'EdgeColor','none','String','H');
% label_h.FontSize = 11;
% label_h.FontWeight ='bold';
% label_i = annotation('textbox',[0.57,0.58,0.2,0.05],'EdgeColor','none','String','I');
% label_i.FontSize = 11;
% label_i.FontWeight ='bold';
% label_n = annotation('textbox',[0.73,0.58,0.2,0.05],'EdgeColor','none','String','J');
% label_n.FontSize = 11;
% label_n.FontWeight ='bold';


%%
%%%
%%%  Analysis for wind exposure
%%%
env = 'wind exposure';

pre_record_name = ['record_pre_learning_',env,'.mat'];
if strcmpi(pla_type_HR_HD, 'Sigmoid')

    record_name = ['record_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_',env,'.mat'];

elseif strcmpi(pla_type_HR_HD, 'linear')

    record_name = ['record_lin_',env,'.mat'];
    W_HR_HD_record_name = ['W_HR_HD_record_lin_',env,'.mat'];
    W_R_HD_record_name = ['W_R_HD_record_lin',env,'.mat'];

end

 

% load data

if exist(pre_record_name,"file")
    load(pre_record_name);
else
    fprintf('\nLoss file %s\n',pre_record_name);
end

if exist(record_name,"file")
    load(record_name);
else
    fprintf('\nLoss file %s\n',record_name);
end

if exist(W_HR_HD_record_name,"file")
    load(W_HR_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_HR_HD_record_name);
end

if exist(W_R_HD_record_name,"file")
    load(W_R_HD_record_name);
else
    fprintf('\nLoss file %s\n',W_R_HD_record_name);
end

load('cue_expose_time.mat')
load('cue_expose_time_0.mat')



%%%
%%% Data analysis for  wind exposure
%%%


%%% Pre learning

%%% Error calculation

% seperate HRN to lHRNs and rHRNs
lhr_0_pre = record_hr_0(2:2:64,:);
lhr_pre =circshift(lhr_0_pre,[1,0]);
% index 64 is in the first group

rhr_pre = record_hr_0(1:2:63,:);

% Population vector of HDNs
hd_pv_pre = F.popuation_vector(record_hd_0,n_hd,(2*pi/n_hd),'row');
lhr_pv_pre = F.popuation_vector(lhr_pre,n_hr/2,0,'row');
rhr_pv_pre = F.popuation_vector(rhr_pre,n_hr/2,(2*pi/n_hr),'row');




%%% Offset

% offset between HRNs and HDNs
off_l_pre = hd_pv_pre - lhr_pv_pre;
off_l_pre = F.change_range(off_l_pre,-180,180,360);% offset from lHRNs to HDNs

off_r_pre = hd_pv_pre - rhr_pv_pre;
off_r_pre = F.change_range(off_r_pre,-180,180,360);% offset from rHRNs to HDNs




range_heading = (0:45:360);

% mean and std of   l-offset with visual cue in velocity bins (-180:45:180) and head direction range (0:45:360)
[l_offstd_prelight_vhd_bin,l_offave_prelight_vhd_bin] = F.cal_2d_bin_average(record_heading_0,record_v_0,off_l_pre,range_heading,range_v_off,0,t_visual_cue,dt_record);


% mean and std of r-offset with visual cue in velocity bins (-180:45:180) and head direction range (0:45:360)
[r_offstd_prelight_vhd_bin,r_offave_prelight_vhd_bin] = F.cal_2d_bin_average(record_heading_0,record_v_0,off_r_pre,range_heading,range_v_off,0,t_visual_cue,dt_record);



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
[err_sw_prelight,~,err_sw_std_prelight,~] = F.ErrorBlock(t_w,dt_record,light_t_pre,dark_t_pre,err_cum_pre);
[err_sw_predark,err_sw_std_predark] = F.ErrorBlock_cue_exposure(t_w,dt_record,dark_t_pre,t_block,t_visual_cue,cue_interval,cue_time,err_cum_pre);






%%% Tracing accuracy

% cut heading and record_t data into blocks
[heading_prelight,heading_predark] = F.cut_block(record_heading_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);
[~,t_predark] = F.cut_block(record_t_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);
[~,cued_t_predark] = F.cut_block(record_t_cue_exposure_in_dark_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);
[v_prelight,v_predark] = F.cut_block(record_v_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);

% remove_cued_data_in_darkness
heading_predark_nocue = F.remove_cue(heading_predark,t_predark,cued_t_predark,1);


% the changing rate of head direction
[v_prelight_2,v_predark_2] = F.changing_rate_calculate(record_heading_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);
v_predark_nocue = F.remove_cue(v_predark_2,t_predark,cued_t_predark,1);

% the changing rate of heading representation
[v_pva_prelight,v_pva_predark] = F.changing_rate_calculate(hd_pv_pre,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);
v_pva_predark_nocue = F.remove_cue(v_pva_predark,t_predark,cued_t_predark,1);

% linear fitting
[kl_prelight,bl_prelight,r2l_prelight] = F.linear_fitting_wind(v_prelight_2,v_pva_prelight,heading_prelight, range_heading,0,100,1);
[kr_prelight,br_prelight,r2r_prelight] = F.linear_fitting_wind(v_prelight_2,v_pva_prelight,heading_prelight, range_heading,-100,0,1);

[kl_predark,bl_predark,r2l_predark] = F.linear_fitting_wind(v_predark_nocue,v_pva_predark_nocue,heading_predark_nocue,range_heading,0,100,1);
[kr_predark,br_predark,r2r_predark] = F.linear_fitting_wind(v_predark_nocue,v_pva_predark_nocue,heading_predark_nocue,range_heading,-100,0,1);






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
Rcs = F.connection_shift(-W_R_HD_record,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');

% mean and std of connection shifts between all lHRNs\rHRNs
lcs_ave = mean(lcs);
lcs_std = std(lcs);
lcs_range = max(lcs)-min(lcs);%range(lcs);

rcs_ave = mean(rcs);
rcs_std = std(rcs);
rcs_range = max(rcs)-min(rcs);%range(rcs);

Rcs_ave = mean(Rcs);
Rcs_std= std(Rcs);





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
[err_sw_light,~,err_sw_std_light,~] = F.ErrorBlock(t_w,dt_record,light_t,dark_t,err_cum);
[err_sw_dark,err_sw_std_dark] = F.ErrorBlock_cue_exposure(t_w,dt_record,dark_t,t_block,t_visual_cue,cue_interval,cue_time,err_cum);




%%% Tracing accuracy

% cut heading and record_t data into blocks
[heading_light,heading_dark] = F.cut_block(record_heading,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);
[~,t_dark] = F.cut_block(record_t,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);
[~,cued_t_dark] = F.cut_block(record_t_cue_exposure_in_dark,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);

% remove_cued_data_in_darkness
heading_dark_nocue = F.remove_cue(heading_dark,t_dark,cued_t_dark,block_num);

% the changing rate of head direction
[v_light,v_dark] = F.changing_rate_calculate(record_heading,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);
v_dark_nocue = F.remove_cue(v_dark,t_dark,cued_t_dark,block_num);

% the changing rate of heading representation
[v_pva_light,v_pva_dark] = F.changing_rate_calculate(hd_pv,light_t,dark_t,dt_record,dt_record,t_visual_cue,t_block);
v_pva_dark_nocue = F.remove_cue(v_pva_dark,t_dark,cued_t_dark,block_num);


% linear fitting

[kl_light,bl_light,r2l_light] = F.linear_fitting_wind(v_light,v_pva_light,heading_light, range_heading,0,100,block_num);
[kr_light,br_light,r2r_light] = F.linear_fitting_wind(v_light,v_pva_light,heading_light, range_heading,-100,0,block_num);

[kl_dark,bl_dark,r2l_dark] = F.linear_fitting_wind(v_dark_nocue,v_pva_dark_nocue,heading_dark_nocue,range_heading,0,100,block_num);
[kr_dark,br_dark,r2r_dark] = F.linear_fitting_wind(v_dark_nocue,v_pva_dark_nocue,heading_dark_nocue,range_heading,-100,0,block_num);




%%% Print Data analysis


fprintf('\nData calculation of environment wind exposure:\n');

% Pre-learnig
fprintf('\nPre-learning,\n');

fprintf('With visual cue\n');
fprintf('E = %.2f %c %.2f\n', err_sw_prelight(1),char(177),err_sw_std_prelight(1));
fprintf('Among different head directions\n' );
fprintf('kl = %.2f %c %.2f;\nrange of kl = %.2f\n', mean(kl_prelight),char(177),std(kl_prelight),max(kl_prelight)-min(kl_prelight));%range(kl_prelight)
fprintf('kr = %.2f %c %.2f;\nrange of kr = %.2f\n', mean(kr_prelight),char(177),std(kr_prelight),max(kr_prelight)-min(kr_prelight));%range(kr_prelight)


% Offsets
fprintf('when v %c (135°/s,180°/s](CCW):\namong different head directions,%cL = %.2f %c %.2f\n', char(8712),char(916),mean(l_offave_prelight_vhd_bin(:,end)),char(177),std(l_offave_prelight_vhd_bin(:,end)));
fprintf('range of %cL = %.2f\n', char(916),max(l_offave_prelight_vhd_bin(:,end))-min(l_offave_prelight_vhd_bin(:,end)));%range(l_offave_prelight_vhd_bin(:,end))
fprintf('%cR = %.2f %c %.2f\n', char(916),mean(r_offave_prelight_vhd_bin(:,end)),char(177),std(r_offave_prelight_vhd_bin(:,end)));
fprintf('range of %cR = %.2f\n', char(916),max(r_offave_prelight_vhd_bin(:,end))-min(r_offave_prelight_vhd_bin(:,end)));%range(r_offave_prelight_vhd_bin(:,end))
fprintf('when v %c (-180°/s,-135°/s](CW):\namong different head directions,%cL = %.2f %c %.2f\n', char(8712),char(916),mean(l_offave_prelight_vhd_bin(:,1)),char(177),std(l_offave_prelight_vhd_bin(:,1)));
fprintf('range of %cL = %.2f\n', char(916),max(l_offave_prelight_vhd_bin(:,1))-min(l_offave_prelight_vhd_bin(:,1)));%range(l_offave_prelight_vhd_bin(:,1))
fprintf('%cR  = %.2f %c %.2f\n',char(916), mean(r_offave_prelight_vhd_bin(:,1)),char(177),std(r_offave_prelight_vhd_bin(:,1)));
fprintf('range of %cR = %.2f\n', char(916),max(r_offave_prelight_vhd_bin(:,1))-min(r_offave_prelight_vhd_bin(:,1)));%range(r_offave_prelight_vhd_bin(:,1))


fprintf('Darkness\n');
fprintf('E = %.2f %c %.2f\n', err_sw_predark(1),char(177),err_sw_std_predark(1));
fprintf('Among different head directions\n' );
fprintf('kl = %.2f %c %.2f;\nrange of kl = %.2f\n', mean(kl_predark),char(177),std(kl_predark),max(kl_predark)-min(kl_predark));%range(kl_predark)
fprintf('kr = %.2f %c %.2f;\nrange of kr = %.2f\n', mean(kr_predark),char(177),std(kr_predark),max(kr_predark)-min(kr_predark));%range(kr_predark)



% Learning
fprintf('\nLearning,\n');


fprintf('Initial,\n');

fprintf('lCS = %.2f %c %.2f\n', lcs_ave(1),char(177),lcs_std(1));
fprintf('range of lCS = %.2f\n', lcs_range(1));
fprintf('rCS = %.2f %c %.2f\n', rcs_ave(1),char(177),rcs_std(1));
fprintf('range of rCS = %.2f\n', rcs_range(1));
fprintf('RCS = %.2f %c %.2f\n', Rcs_ave(1),char(177),Rcs_std(1));


for i  = 1:1:block_num

    j = fix(t_block*i/dt_W_record)+1;


    fprintf(['\nBlock',num2str(i),'\n']);

    fprintf('Conection Shift\n');
    fprintf('lCS = %.2f %c %.2f\n', lcs_ave(j),char(177),lcs_std(j));
    fprintf('range of lCS = %.2f\n', lcs_range(j));
    fprintf('rCS = %.2f %c %.2f\n', rcs_ave(j),char(177),rcs_std(j));
    fprintf('range of rCS = %.2f\n', rcs_range(j));
    fprintf('RCS = %.2f %c %.2f\n', Rcs_ave(j),char(177),Rcs_std(j));

    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_light(i),char(177),err_sw_std_light(i));
    fprintf('Among different head directions\n' );
    fprintf('kl = %.2f %c %.2f;\nrange of kl = %.2f\n', mean(kl_light(i,:)),char(177),std(kl_light(i,:)),max(kl_light(i,:))-min(kl_light(i,:)));%range(kl_light(i,:))
    fprintf('kr = %.2f %c %.2f;\nrange of kr = %.2f\n', mean(kr_light(i,:)),char(177),std(kr_light(i,:)),max(kr_light(i,:))-min(kr_light(i,:)));%range(kr_light(i,:))


    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_dark(i),char(177),err_sw_std_dark(i));
    fprintf('kl = %.2f %c %.2f;\nrange of kl = %.2f\n', mean(kl_dark(i,:)),char(177),std(kl_dark(i,:)),max(kl_dark(i,:))-min(kl_dark(i,:)));%range(kl_dark(i,:))
    fprintf('kr = %.2f %c %.2f;\nrange of kr = %.2f\n', mean(kr_dark(i,:)),char(177),std(kr_dark(i,:)),max(kr_dark(i,:))-min(kr_dark(i,:)));%range(kr_dark(i,:))

end


%%
% figure(4)
% set(gcf,'unit','inch','position',[1 -1 8.5 11]);

% v_cue varies with v and head direction
subplot(12,16,177);
set(gca,'unit','inch','position',[3.6 4.3 0.8 0.9]);

[~,v_cue_prelight] = F.v_trans(v_prelight,'wind exposure',g_re,g_dis_l,g_dis_r,v_wind,0,heading_prelight);
range_v = (-200:25:200);
range_heading = (0:22.5:360);
[~,v_cue_tuning] = F.cal_2d_bin_average(heading_prelight,v_prelight,v_cue_prelight,range_heading,range_v,0,t_visual_cue-0.1,dt_record);

v_cue_tuning_filled = fillmissing(v_cue_tuning, 'movmean', [1 1]);
h = imagesc(flipud(v_cue_tuning_filled(:,end-3:end)),[75,225]);
min(v_cue_tuning_filled(:,end-3:end))
max(v_cue_tuning_filled(:,end-3:end))
set(h,'alphadata',~isnan(v_cue_tuning_filled(:,end-3:end)));
set(gca,'ydir','normal')
xlabel('\itv\rm_{mn} (°/s)','position',[2.5 -2.8]);
ylabel('\it\mu\rm_{cue} (°)','position',[-0.7 8.5]);
yticks([0.5 4.5 8.5 12.5 16.5])
xticks([0.5 2.5 4.5])
set(gca,'XTickLabelRotation',0);
set(gca,'XTickLabel',{'100','150','200'})
set(gca,'YTickLabel',{'0','','180','','360'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar;
c.Position(1) = 0.525;
c.Position(2) = 0.39;
c.Position(3) = 0.01;
cticks_1 = ([0 1]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'75','225'})
set(gca,'Fontsize',8);
annotation('textbox',[0.5,0.48,0.1,0.02],'EdgeColor','none','Fontsize',8,'String','\itv\rm_{cue} (°/s)')



% offsets in high velocity varies with head direction
subplot(12,16,177);
set(gca,'unit','inch','position',[5.2 4.3 1 0.9]);

range_heading = (0:45:360);
heading_labels = range_heading(1:(end-1))+22.5;

scatter(heading_labels,l_offave_prelight_vhd_bin(:,end),10,[0.13 0.745 0.43],'filled')
hold on

e_l = errorbar(heading_labels,l_offave_prelight_vhd_bin(:,end),l_offstd_prelight_vhd_bin(:,end),'Color',[0.13 0.745 0.43],'LineWidth',1);
% set(e,'LineStyle','none');
hold on

scatter(heading_labels,r_offave_prelight_vhd_bin(:,1),10,[0.9 0.525 0.198],'filled')
hold on
e_r = errorbar(heading_labels,r_offave_prelight_vhd_bin(:,1),r_offstd_prelight_vhd_bin(:,1),'Color',[0.9 0.525 0.198],'LineWidth',1);
% set(e,'LineStyle','none');

xlim([0 360]);
ylim([-50,50]);
xticks([0 90 180 270 360])
yticks([-50 -25 0 25 50])
set(gca,'XTickLabelRotation',0);
set(gca,'XTickLabel',{'0','','180','','360'})
set(gca,'YTickLabel',{'-50','','0','','50'})
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
xlabel('\it\mu\rm_{cue} (°)','position',[180 -67]);
ylabel('\Delta (°)','position',[-60 0]);
set(gca,'Fontsize',8);
box off


annotation('textbox',[5.2/8.5+0.005,4.25/11,0.1,0.1],'EdgeColor','none','FontSize',12,'String','\Delta\rm_{l}','Color', [0.13 0.745 0.43])
annotation('textbox',[5.2/8.5+0.005,3.80/11,0.1,0.1],'EdgeColor','none','FontSize',12,'String','\Delta\rm_{r}','Color', [0.9 0.525 0.198])



% Connection shift of HRNs changing with simulation
subplot(12,16,177);
set(gca,'unit','inch','position',[6.6 4.3 1 0.9]);

lines_num = 5;
step = 100;
start_point = 1;

lhr_indice = F.neuron_indice(n_hr/2,0)*180/pi;
rhr_indice = F.neuron_indice(n_hr/2,2*pi/n_hr)*180/pi;

for i = 1:1:lines_num

    plot(rhr_indice,abs(rcs(:,start_point+step*(i-1))),'LineWidth',2,'Color',[0.9 0.525 0.3 0+i*0.15]);
    hold on
    plot(lhr_indice,abs(lcs(:,start_point+step*(i-1))),'LineWidth',2,'Color',[0.13 0.745 0.23 0+i*0.15]);   
    hold on

end

ylabel('\it\psi\rm^{HRN\rightarrowHDN} (°)','position',[-65 22.5], 'FontSize', 10);
xlabel('HRN (°)','position',[180 -8]);
xlim([0,360]);
ylim([0,40]);
xticks([0 90 180 270 360])
yticks([0 10 20 30 40])
set(gca,'XTickLabelRotation',0);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
%%

annotation('textbox',[7.6/8.5+0.005,3.8/11,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm^{lHRN\rightarrowHDN}','Color', [0.13 0.745 0.43])
annotation('textbox',[7.6/8.5+0.005,4.0/11,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm^{rHRN\rightarrowHDN}','Color', [0.9 0.525 0.198])

% v_cue influenced by wind
subplot(12,16,177);
set(gca,'unit','inch','position',[0.51 3.9  3.08*0.75 2.1*0.75]);
plastic = imread('Setup-4-5.png');
imshow(plastic)

%%


%%% Labels
% 
% label_k = annotation('textbox',[0.06,0.44,0.2,0.05],'EdgeColor','none','String','K');
% label_k.FontSize = 11;
% label_k.FontWeight ='bold';
% label_l = annotation('textbox',[0.365,0.44,0.2,0.05],'EdgeColor','none','String','L');
% label_l.FontSize = 11;
% label_l.FontWeight ='bold';
% label_m = annotation('textbox',[0.57,0.44,0.2,0.05],'EdgeColor','none','String','M');
% label_m.FontSize = 11;
% label_m.FontWeight ='bold';
% label_n = annotation('textbox',[0.73,0.44,0.2,0.05],'EdgeColor','none','String','N');
% label_n.FontSize = 11;
% label_n.FontWeight ='bold';


label_a = annotation('textbox',[0.04,0.85,0.2,0.05],'EdgeColor','none','String','a');
label_a.FontSize = 11;
label_a.FontWeight ='bold';
label_b = annotation('textbox',[0.04,0.73,0.2,0.05],'EdgeColor','none','String','b');
label_b.FontSize = 11;
label_b.FontWeight ='bold';
label_c = annotation('textbox',[0.385,0.85,0.2,0.05],'EdgeColor','none','String','c');
label_c.FontSize = 11;
label_c.FontWeight ='bold';
% label_d = annotation('textbox',[0.713,0.85,0.2,0.05],'EdgeColor','none','String','D');
% label_d.FontSize = 11;
% label_d.FontWeight ='bold';
label_e = annotation('textbox',[0.385,0.73,0.2,0.05],'EdgeColor','none','String','d');
label_e.FontSize = 11;
label_e.FontWeight ='bold';
label_f = annotation('textbox',[0.713,0.73,0.2,0.05],'EdgeColor','none','String','e');
label_f.FontSize = 11;
label_f.FontWeight ='bold';


label_g = annotation('textbox',[0.04,0.59,0.2,0.05],'EdgeColor','none','String','f');
label_g.FontSize = 11;
label_g.FontWeight ='bold';
label_h = annotation('textbox',[0.355,0.59,0.2,0.05],'EdgeColor','none','String','g');
label_h.FontSize = 11;
label_h.FontWeight ='bold';
label_i = annotation('textbox',[0.57,0.59,0.2,0.05],'EdgeColor','none','String','h');
label_i.FontSize = 11;
label_i.FontWeight ='bold';
% label_n = annotation('textbox',[0.73,0.59,0.2,0.05],'EdgeColor','none','String','J');
% label_n.FontSize = 11;
% label_n.FontWeight ='bold';


label_k = annotation('textbox',[0.04,0.45,0.2,0.05],'EdgeColor','none','String','i');
label_k.FontSize = 11;
label_k.FontWeight ='bold';
label_l = annotation('textbox',[0.365,0.45,0.2,0.05],'EdgeColor','none','String','j');
label_l.FontSize = 11;
label_l.FontWeight ='bold';
label_m = annotation('textbox',[0.57,0.45,0.2,0.05],'EdgeColor','none','String','k');
label_m.FontSize = 11;
label_m.FontWeight ='bold';
label_n = annotation('textbox',[0.73,0.45,0.2,0.05],'EdgeColor','none','String','l');
label_n.FontSize = 11;
label_n.FontWeight ='bold';

exportgraphics(gcf, 'figure_3.pdf', 'ContentType', 'vector');
% print('figure_3.png', '-dpng', '-r1200');
%print('figure_3.pdf', '-dpdf', '-r600');
%print('myfigure_300dpi-9.png', '-dpng', '-r300');
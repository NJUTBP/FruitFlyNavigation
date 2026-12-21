
run('parameters.m')

%%% import function
F = function_4();


%%% import data

load('record_pre_learning.mat')

if strcmpi(stimulate_type,'continued')
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        load('record_learn.mat')
        load('W_HR_HD_record_learn.mat')
        load('W_R_HD_record_learn.mat')
        load('record_probe.mat')
        load('W_HR_HD_record_probe.mat')
        load('W_R_HD_record_probe.mat')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        load('record_learn_lin.mat')
        load('W_HR_HD_record_learn_lin.mat')
        load('W_R_HD_record_learn_lin.mat')
        load('record_probe_lin.mat')
        load('W_HR_HD_record_probe_lin.mat')
        load('W_R_HD_record_probe_lin.mat')
    end

elseif strcmpi(stimulate_type,'shifted')
   if strcmpi(pla_type_HR_HD, 'Sigmoid')
        load('record_learn_shifted.mat')
        load('W_HR_HD_record_learn_shifted.mat')
        load('W_R_HD_record_learn_shifted.mat')
        load('record_probe_shifted.mat')
        load('W_HR_HD_record_probe_shifted.mat')
        load('W_R_HD_record_probe_shifted.mat')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        load('record_learn_lin_shifted.mat')
        load('W_HR_HD_record_learn_lin_shifted.mat')
        load('W_R_HD_record_learn_lin_shifted.mat')
        load('record_learn_lin_shifted.mat')
        load('W_HR_HD_record_learn_lin_shifted.mat')
        load('W_R_HD_record_learn_lin_shifted.mat')
    end
end


%%% Calulation


%%%
%%% Pre-learning
%%%

%%% Error calculation

% Population vector of HDNs
hd_pv_pre = F.popuation_vector(record_hd_0,n_hd,(2*pi/n_hd),'row');

% pinning offset between head direction(visual cue) and heading representation
pin_off_pre = record_heading_0-hd_pv_pre;
pin_off_pre = F.change_range(pin_off_pre,-180,180,360);

% remove first 10-s data
pin_off_pretrim10 = F.data_select_time(pin_off_pre,10,t_block,dt_record,'column');
pin_off_prelighttrim10 = F.data_select_time(pin_off_pre,10,t_visual_cue,dt_record,'column');

pin_off_pre_ave = mean(pin_off_prelighttrim10);
pin_off_pre_std = std(pin_off_prelighttrim10);


% pinning offset between inversed head direction and heading representation

pin_off_in_pre = -record_heading_0-hd_pv_pre;
pin_off_in_pre = F.change_range(pin_off_in_pre,-180,180,360);

% remove first 10-s data
pin_off_in_pretrim10 = F.data_select_time(pin_off_in_pre,10,t_block,dt_record,'column');
pin_off_in_prelighttrim10 = F.data_select_time(pin_off_in_pre,10,t_visual_cue,dt_record,'column');

pin_off_in_pre_ave = mean(pin_off_in_prelighttrim10);
pin_off_in_pre_std = std(pin_off_in_prelighttrim10);




%cumulative error between heading representation and real-time head direction(visual cue defined)
err_cum_pre = pin_off_pre-pin_off_pretrim10(1,1);
err_cum_pre = F.change_range(err_cum_pre,-180,180,360);

% scheduleBlocks of different blocks
% first column for start time and second column for end time
[light_t_pre,dark_t_pre] = F.ScheduleBlocks(1,t_block,t_visual_cue);

% mean and std of absolute errors within sliding windows for each block
[err_sw_prelight,err_sw_predark,err_sw_std_prelight,err_sw_std_predark] = F.ErrorBlock(t_w,dt_record,light_t_pre,dark_t_pre,err_cum_pre);




%%% Tracing accuracy

% the changing rate of head direction
[v_probelight_2,v_predark] = F.changing_rate_calculate(record_heading_0,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);

% the changing rate of heading representation
[v_pva_prelight,v_pva_predark] = F.changing_rate_calculate(hd_pv_pre,light_t_pre,dark_t_pre,dt_record,dt_record,t_visual_cue,t_block);


% linear fitting
[k_prelight,b_prelight,r2_prelight] = F.linear_fitting(v_probelight_2,v_pva_prelight,-100,100,1);
[k_predark,b_predark,r2_predark] = F.linear_fitting(v_predark,v_pva_predark,-100,100,1);


%%%
%%% Learn
%%%



% seperate HRN to lHRNs and rHRNs
W_HR_HD_r_learn = W_HR_HD_record_learn(:,1:2:63,:);
W_HR_HD_l_0_learn = W_HR_HD_record_learn(:,2:2:64,:);
W_HR_HD_l_learn = circshift(W_HR_HD_l_0_learn,[0,1,0]);


%%% connection shift

% connection shift of each lHRN/ rHRN/ RN
lcs_learn = F.connection_shift(W_HR_HD_l_learn,n_hd,(2*pi/n_hd),n_hr/2, 0,'row');
rcs_learn = F.connection_shift(W_HR_HD_r_learn,n_hd,(2*pi/n_hd),n_hr/2, (2*pi/n_hr),'row');
Rcs_learn = F.connection_shift(-W_R_HD_record_learn,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');
% inversed connection shift of each RN
Rcs_in_learn = F.connection_shift_inversed(-W_R_HD_record_learn,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');

% mean and std of connection shifts between all lHRNs\rHRNs\ RNs
lcs_ave_learn = mean(lcs_learn);
lcs_std_learn = std(lcs_learn);

rcs_ave_learn = mean(rcs_learn);
rcs_std_learn= std(rcs_learn);

Rcs_ave_learn = mean(Rcs_learn);
Rcs_std_learn= std(Rcs_learn);

Rcs_in_ave_learn = mean(Rcs_in_learn);
Rcs_in_std_learn= std(Rcs_in_learn);




%%%
%%% Probe
%%%


%%% Error calculation

lhr_0_probe = record_hr_probe(2:2:64,:);
lhr_probe =circshift(lhr_0_probe,[1,0]);
% index 64 is in the first group

rhr_probe = record_hr_probe(1:2:63,:);


% Population vector of HDNs
hd_pv_probe = F.popuation_vector(record_hd_probe,n_hd,(2*pi/n_hd),'row');
lhr_pv_probe = F.popuation_vector(lhr_probe,n_hr/2,0,'row');
rhr_pv_probe = F.popuation_vector(rhr_probe,n_hr/2,(2*pi/n_hr),'row');




%%% Offset
% offset between HRNs and HDNs 
off_l_probe = hd_pv_probe - lhr_pv_probe;
off_l_probe = F.change_range(off_l_probe,-180,180,360);% offset from lHRNs to HDNs

off_r_probe = hd_pv_probe - rhr_pv_probe;
off_r_probe = F.change_range(off_r_probe,-180,180,360);% offset from rHRNs to HDNs


% the activity of lHRN/rHRN in the PVA-estimated direction
s_lHR_pv_probe = F.shr_at_PVA(n_hr/2,0,lhr_pv_probe,lhr_probe);
s_rHR_pv_probe = F.shr_at_PVA(n_hr/2,(360/n_hr),rhr_pv_probe,rhr_probe);




% select data with visual cue in block 1 of probe phase
v_probelight = F.data_select_time(record_v_probe,0,t_visual_cue,dt_record,'column');

off_l_probelight = F.data_select_time(off_l_probe,0,t_visual_cue,dt_record,'column');
off_r_probelight = F.data_select_time(off_r_probe,0,t_visual_cue,dt_record,'column');

s_lHR_pv_probelight = F.data_select_time(s_lHR_pv_probe,0,t_visual_cue,dt_record,'column');
s_rHR_pv_probelight = F.data_select_time(s_rHR_pv_probe,0,t_visual_cue,dt_record,'column');

% mean and std of l-offset with visual cue in velocity bins (-180:45:180);
[l_offstd_probelight_vbin1,l_offave_probelight_vbin1] = F.binned_mean(v_probelight,off_l_probelight,range_v_off);

% mean and std of r-offset with visual cue in velocity bins (-180:45:180);
[r_offstd_probelight_vbin1,r_offave_probelight_vbin1] = F.binned_mean(v_probelight,off_r_probelight,range_v_off);





% scheduleBlocks of different blocks
% first column for start time and second column for end time
[light_t_probe,dark_t_probe] = F.ScheduleBlocks(block_num_probe,t_block,t_visual_cue);


% pinning offset between head direction(visual cue) and heading representation
pin_off_probe = record_heading_probe-hd_pv_probe;
pin_off_probe = F.change_range(pin_off_probe,-180,180,360);


[pin_off_probe_ave,pin_off_probe_std] = F.Pinning_offset_Block(light_t_probe,pin_off_probe,dt_record,'column');



% pinning offset between head direction(inversed) and heading representation
pin_off_in_probe = -record_heading_probe-hd_pv_probe;
pin_off_in_probe = F.change_range(pin_off_in_probe,-180,180,360);

% remove first 10-s data
pin_off_in_probetrim10 = F.data_select_time(pin_off_in_probe,10,T_probe,dt_record,'column');

[pin_off_in_probe_ave,pin_off_in_probe_std] = F.Pinning_offset_Block(light_t_probe,pin_off_in_probe,dt_record,'column');



%cumulative error between heading representation and real-time head direction(inversed)
err_cum_probe = pin_off_in_probe-pin_off_in_probetrim10(1,1);
err_cum_probe = F.change_range(err_cum_probe,-180,180,360);

% mean and std of absolute errors within sliding windows for each block
[err_sw_probelight,err_sw_probedark,err_sw_std_probelight,err_sw_std_probedark] = F.ErrorBlock(t_w,dt_record,light_t_probe,dark_t_probe,err_cum_probe);



%%% Tracing accuracy

% the changing rate of head direction
[v_probelight_2,v_probedark_2] = F.changing_rate_calculate(record_heading_probe,light_t_probe,dark_t_probe,dt_record,dt_record,t_visual_cue,t_block);

% the changing rate of heading representation
[v_pva_probelight,v_pva_probedark] = F.changing_rate_calculate(hd_pv_probe,light_t_probe,dark_t_probe,dt_record,dt_record,t_visual_cue,t_block);


% linear fitting
[k_probelight,b_probelight,r2_probelight] = F.linear_fitting(v_probelight_2,v_pva_probelight,-100,100,block_num_probe);
[k_probedark,b_probedark,r2_probedark] = F.linear_fitting(v_probedark_2,v_pva_probedark,-100,100,block_num_probe);







% seperate HRN to lHRNs and rHRNs
W_HR_HD_r_probe = W_HR_HD_record_probe(:,1:2:63,:);
W_HR_HD_l_0_probe = W_HR_HD_record_probe(:,2:2:64,:);
W_HR_HD_l_probe = circshift(W_HR_HD_l_0_probe,[0,1,0]);


%%% connection shift

% connection shift of each lHRN/ rHRN
lcs_probe = F.connection_shift(W_HR_HD_l_probe,n_hd,(2*pi/n_hd),n_hr/2, 0,'row');
rcs_probe = F.connection_shift(W_HR_HD_r_probe,n_hd,(2*pi/n_hd),n_hr/2, (2*pi/n_hr),'row');
Rcs_probe = F.connection_shift(-W_R_HD_record_probe,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');
% inversed cnnection shift
Rcs_in_probe = F.connection_shift_inversed(-W_R_HD_record_probe,n_hd,(2*pi/n_hd),n_r, (2*pi/n_r),'row');

% mean and std of connection shifts between all lHRNs\rHRNs
lcs_ave_probe = mean(lcs_probe);
lcs_std_probe = std(lcs_probe);

rcs_ave_probe = mean(rcs_probe);
rcs_std_probe= std(rcs_probe);

Rcs_ave_probe = mean(Rcs_probe);
Rcs_std_probe= std(Rcs_probe);

Rcs_in_ave_probe = mean(Rcs_in_probe);
Rcs_in_std_probe= std(Rcs_in_probe);



%%% Print Data analysis


fprintf('\nData calculation:\n');
fprintf('\nPre-learning,\n');

fprintf('With visual cue\n');
fprintf('E = %.2f %c %.2f\n', err_sw_prelight(1),char(177),err_sw_std_prelight(1));
fprintf('k = %.2f, R%c = %.2f\n', k_prelight(1),char(178),r2_prelight(1));


fprintf('Darkness\n');
fprintf('E = %.2f %c %.2f\n', err_sw_predark(1),char(177),err_sw_std_predark(1));
fprintf('k = %.2f, R%c = %.2f\n', k_predark(1),char(178),r2_predark(1));

fprintf('Pining offset\n');
fprintf('Off_pin = %.2f %c %.2f\n', pin_off_pre_ave(1),char(177),pin_off_pre_std(1));
fprintf('Inversed pining offset\n');
fprintf('Off_pin_in = %.2f %c %.2f\n', pin_off_in_pre_ave(1),char(177),pin_off_in_pre_std(1));


fprintf('\nLearn,\n');

fprintf('Conection Shift\n');
fprintf('Start\n');
fprintf('lCS = %.2f %c %.2f\n', lcs_ave_learn(1),char(177),lcs_std_learn(1));
fprintf('rCS = %.2f %c %.2f\n', rcs_ave_learn(1),char(177),rcs_std_learn(1));
fprintf('RCS = %.2f %c %.2f\n', Rcs_ave_learn(1),char(177),Rcs_std_learn(1));
fprintf('RCS_in = %.2f %c %.2f\n', Rcs_in_ave_learn(1),char(177),Rcs_in_std_learn(1));

fprintf('End\n');
fprintf('lCS = %.2f %c %.2f\n', lcs_ave_learn(end),char(177),lcs_std_learn(end));
fprintf('rCS = %.2f %c %.2f\n', rcs_ave_learn(end),char(177),rcs_std_learn(end));
fprintf('RCS = %.2f %c %.2f\n', Rcs_ave_learn(end),char(177),Rcs_std_learn(end));
fprintf('RCS = %.2f %c %.2f\n', Rcs_in_ave_learn(end),char(177),Rcs_in_std_learn(end));



for i  = 1:1:block_num_probe

    j = fix(t_block*i/dt_W_record)+1;


    fprintf(['\nBlock',num2str(i),'\n']);

    fprintf('Conection Shift\n');
    fprintf('lCS = %.2f %c %.2f\n', lcs_ave_probe(j),char(177),lcs_std_probe(j));
    fprintf('rCS = %.2f %c %.2f\n', rcs_ave_probe(j),char(177),rcs_std_probe(j));
    fprintf('RCS = %.2f %c %.2f\n', Rcs_ave_probe(j),char(177),Rcs_std_probe(j));
    fprintf('RCS_in = %.2f %c %.2f\n', Rcs_in_ave_probe(j),char(177),Rcs_in_std_probe(j));

    fprintf('With visual cue\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_probelight(i),char(177),err_sw_std_probelight(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_probelight(i),char(178),r2_probelight(i));

    fprintf('Darkness\n');
    fprintf('E = %.2f %c %.2f\n', err_sw_probedark(i),char(177),err_sw_std_probedark(i));
    fprintf('k = %.2f, R%c = %.2f\n', k_probedark(i),char(178),r2_probedark(i));

    fprintf('Pining offset\n');
    fprintf('Off_pin = %.2f %c %.2f\n', pin_off_probe_ave(i),char(177),pin_off_probe_std(i));
    fprintf('Inversed pining offset\n');
    fprintf('Off_pin_in = %.2f %c %.2f\n', pin_off_in_probe_ave(1),char(177),pin_off_in_probe_std(1));

end





%%%
%%% Figure
%%%



% figure(1)
figure('Renderer', 'painters');
set(gcf,'unit','inch','position',[5 -0.5 8.5 11]);


% heading representation of HDNs in stimulation phase
subplot(13,16,1);
set(gca,'unit','inch','position',[1.4 5.3 2.2 0.8]);

yyaxis left
imagesc(record_hd_learn,[0,1])
set(gca,'ydir','normal')
ylabel('HDN (°)','position',[18600 32]);
yticks([1 32 64])
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ycolor',[0 0 0])

yyaxis right
scatter(record_t_learn/dt_record,360-record_heading_learn,3,[1 0 0],'filled')
ylim([0,360]);
yticks([0 180 360])
ylabel('360 - \it\mu\rm_{cue} (°)','position',[31100 180]);
set(gca,'ycolor',[1 0 0]);

xlim([200/dt_record,300/dt_record]);
xticks([200/dt_record 250/dt_record 300/dt_record])
xlabel('Time (s)','position',[25000 -15]);
set(gca,'XTickLabel',{'200','250','300'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on
c = colorbar('horiz');
c.Position(1) = 3.6/8.5-0.12;
c.Position(2) = 6.1/11+0.005;
c.Position(3) = 0.12;
c.Position(4) = 0.009;
cticks_1 = ([]);
set(c,'YTick',cticks_1)
set(gca,'Fontsize',8);

annotation('textbox',[3.6/8.5-0.16,6.1/11+0.015,0.2,0.008],'EdgeColor','none','FontSize',8,'String','\itS\rm_{HDN}')
annotation('textbox',[3.6/8.5-0.13,6.1/11+0.022,0.2,0.008],'EdgeColor','none','FontSize',8,'String','0')
annotation('textbox',[3.6/8.5-0.011,6.1/11+0.022,0.2,0.008],'EdgeColor','none','FontSize',8,'String','1')



% initial connection from RNs to HDNs 
subplot(13,16,1);
set(gca,'unit','inch','position',[4.6 8 0.9 0.75]);

W_R_HD = W_R_HD_record_learn(:,:,1);
imagesc(W_R_HD,[0,0.8])

set(gca,'ydir','normal')
ylabel('HDN (°)','position',[-20 32]);
xlabel('RN (°)','position',[33 -16]);
xticks([1 32 64])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-10,'0','Color','k','FontSize',8)
text(24,-10,'180','Color','k','FontSize',8)
text(53,-10,'360','Color','k','FontSize',8)
annotation('textbox',[4.8/8.5,8.9/11,0.2,0.008],'EdgeColor','none','String','Block 0')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on



% connection from RNs to HDNs after stimulation phase
subplot(12,16,1);
set(gca,'unit','inch','position',[5.9 8 0.9 0.75]);

W_R_HD = W_R_HD_record_learn(:,:,end);
imagesc(W_R_HD,[0,0.8])

set(gca,'ydir','normal')
xlabel('RN (°)','position',[32 -16]);
xticks([1 32 64])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-10,'0','Color','k','FontSize',8)
text(24,-10,'180','Color','k','FontSize',8)
text(53,-10,'360','Color','k','FontSize',8)
annotation('textbox',[6.0/8.5,8.9/11,0.2,0.008],'EdgeColor','none','String','Stimulation')

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar;
c.Position(1) = 6.8/8.5+0.01;
c.Position(2) = 8/11;
c.Position(3) = 0.015;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.8'})
annotation('textbox',[6.7/8.5+0.005,8.9/11,0.2,0.008],'EdgeColor','none','FontSize',8,'String','\itW\rm^{RN\rightarrowHDN}')





% initial connection from lHRNs to HDNs 
subplot(12,16,1);
set(gca,'unit','inch','position',[4.6 6.85 0.4 0.75]);

W_l = W_HR_HD_l_learn(:,:,1);
imagesc(W_l,[0,0.3])
set(gca,'ydir','normal')
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

ylabel('HDN (°)','position',[-21 32]);
xlabel('lHRN (°)','position',[17 -17]);
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-12,'0','Color','k','FontSize',7)
text(18,-12,'360','Color','k','FontSize',7)

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on




% initial connection from rHRNs to HDNs 
subplot(12,16,1);
set(gca,'unit','inch','position',[5.1 6.85 0.4 0.75]);

W_r = W_HR_HD_r_learn(:,:,1);
imagesc(W_r,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

set(gca,'ydir','normal')
xlabel('rHRN (°)','position',[17 -17]);
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-12,'0','Color','k','FontSize',7)
text(20,-12,'360','Color','k','FontSize',7)

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on



% connection from lHRNs to HDNs after stimulation phase
subplot(12,16,1);
set(gca,'unit','inch','position',[5.9 6.85 0.4 0.75]);

W_l = W_HR_HD_l_learn(:,:,end);
imagesc(W_l,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

set(gca,'ydir','normal')
xlabel('lHRN (°)','position',[17 -17]);
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-12,'0','Color','k','FontSize',7)
text(18,-12,'360','Color','k','FontSize',7)

box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on


% connection from rHRNs to HDNs after stimulation phase
subplot(12,16,1);
set(gca,'unit','inch','position',[6.4 6.85 0.4 0.75]);

W_r = W_HR_HD_r_learn(:,:,end);
imagesc(W_r,[0,0.3])
hold on

line_x = [1,32];
line_y = [1,64];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5);

set(gca,'ydir','normal')
xlabel('rHRN (°)','position',[17 -17]);
xticks([1 16 32])
yticks([1 32 64])
set(gca,'XTickLabel',{'','',''})
set(gca,'YTickLabel',{'','',''})
set(gca,'ticklength',[0.03 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);

text(-1,-12,'0','Color','k','FontSize',7)
text(20,-12,'360','Color','k','FontSize',7)
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on

c = colorbar;
c.Position(1) = 6.8/8.5+0.01;
c.Position(2) = 6.85/11;
c.Position(3) = 0.015;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.3'})

annotation('textbox',[6.7/8.5+0.005,0.705,0.2,0.008],'EdgeColor','none','FontSize',8,'String','\itW\rm^{HRN\rightarrowHDN}')







% heading representation of HDNs in probe phase
subplot(12,16,1);
set(gca,'unit','inch','position',[4.6 5.3 2.2 0.8]);

yyaxis left
imagesc(record_hd_probe,[0,1])
set(gca,'ydir','normal')


ylabel('HDN (°)','position',[18700 32]);
yticks([1 32 64])
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ycolor',[0 0 0])

yyaxis right
scatter(record_t_probe/dt_record,360-record_heading_probe,3,[1 0 0],'filled')
ylim([0,360]);
yticks([0 180 360])
ylabel('360 - \it\mu\rm_{cue} (°)','position',[31100 180]);
set(gca,'ycolor',[1 0 0]);

xlim([200/dt_record,300/dt_record]);
xticks([200/dt_record 250/dt_record 300/dt_record])
xlabel('Time (s)','position',[25000 -15]);
set(gca,'XTickLabel',{'200','250','300'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');


box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on



c = colorbar('horiz');
c.Position(1) = 6.8/8.5-0.12;
c.Position(2) = 6.1/11+0.005;
c.Position(3) = 0.12;
c.Position(4) = 0.009;
cticks_1 = ([]);
set(c,'YTick',cticks_1)
set(gca,'Fontsize',8);

annotation('textbox',[6.8/8.5-0.16,6.1/11+0.015,0.2,0.008],'EdgeColor','none','FontSize',8,'String','\itS\rm_{HDN}')
annotation('textbox',[6.8/8.5-0.13,6.1/11+0.022,0.2,0.008],'EdgeColor','none','FontSize',8,'String','0')
annotation('textbox',[6.8/8.5-0.011,6.1/11+0.022,0.2,0.008],'EdgeColor','none','FontSize',8,'String','1')





% % offset between lHRNs and rHRNs in block 1 of probe phase
% subplot(12,16,1);
% set(gca,'unit','inch','position',[1.4 4.0 0.55 1.1]);
% 
% scatter(s_lHR_pv_probelight,off_l_probelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% range_step = 0.01;
% range_x_0 = (0:range_step:max(s_lHR_pv_probelight));
% range_x = range_x_0(1:1:end-1)+range_step/2;
% [~,l_offave_probe_sbin] = F.binned_mean(s_lHR_pv_probelight,off_l_probelight,range_x_0);
% scatter(range_x, l_offave_probe_sbin,10,[0.13 0.745 0.43],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% 
% xlabel('\itS\rm^{lHRN}','position',[0.375 -75]);
% ylabel('\it\Delta\rm_l (°)','position',[-0.3 -22.5]);
% xlim([0,0.7]);
% ylim([-60,15]);
% yticks([-60 -30 0 15])
% xticks([0 0.3 0.6])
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
% 
% 
% % offset between rHRNs and rHRNs in block 1 of probe phase
% subplot(12,16,1);
% set(gca,'unit','inch','position',[2.0 4.0 0.55 1.1]);
% 
% yyaxis right
% 
% scatter(s_rHR_pv_probelight,off_r_probelight,1,[0.75 0.75 0.75],'filled')
% hold on
% 
% [~,r_offave_probe_sbin] = F.binned_mean(s_rHR_pv_probelight,off_r_probelight,range_x_0);
% scatter(range_x, r_offave_probe_sbin,10,[0.9 0.525 0.198],'filled')
% hold on
% 
% line_x = [-200,200];
% line_y = [0,0];
% plot(line_x,line_y,'--','Color',[0.06 0.30 0.545],'LineWidth',1.5);
% 
% xlabel('\itS\rm^{rHRN}','position',[0.375 -0.21]);
% ylabel('\it\Delta\rm_r (°)','position',[0.95 22.5]);
% xlim([0.0,0.7]);
% ylim([-15,60]);
% yticks([-15 0 30 60])
% xticks([0 0.3 0.6])
% set(gca,'XTickLabelRotation',0);
% set(gca,'ticklength',[0.02 0.0]);
% set(gca,'tickdir','out');
% set(gca,'Fontsize',8);
% 
% yyaxis left
% set(gca,'YTick',[]);
% box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box on



% Connection shift varies with blocks
subplot(12,16,1);
set(gca,'unit','inch','position',[4.6 3.8 2.2 1.1]);

block_step = fix(t_block/dt_W_record);
block_indice = (0:1:8);
scatter(block_indice,lcs_ave_probe(1:block_step:end),10,[0.13 0.745 0.43],'filled')
hold on

e_l = errorbar(block_indice,lcs_ave_probe(1:block_step:end),lcs_std_probe(1:block_step:end),'Color',[0.13 0.745 0.43],'LineWidth',1);
% set(e_l,'LineStyle','none');
hold on

scatter(block_indice,rcs_ave_probe(1:block_step:end),10,[0.9 0.525 0.198],'filled')
hold on
e_r = errorbar(block_indice,rcs_ave_probe(1:block_step:end),rcs_std_probe(1:block_step:end),'Color',[0.9 0.525 0.198],'LineWidth',1);
% set(e_r,'LineStyle','none');

xlabel('Block','position',[4 -55]);
ylabel('\it\psi (°)','position',[-1.0 0]);
xlim([0,8]);
ylim([-40,40]);
xticks([0 2 4 6 8])
yticks([-40 -20 0  20 40])
set(gca,'YTickLabel',{'-40','-20','0','20','40'})
set(gca,'XTickLabel',{'Stim.','2','4','6','8'})
set(gca,'ticklength',[0.02 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
% ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
% set(ax2,'linewidth',0.5)
% set(ax2,'YTick',[]);
% set(ax2,'XTick',[]);
% box off


annotation('textbox',[3.6/8.5+0.005+0.38,3.0/11,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{l}','Color', [0.13 0.745 0.43])
annotation('textbox',[3.6/8.5+0.005+0.38,3.7/11,0.1,0.1],'EdgeColor','none','FontSize',10,'String','\it\psi\rm_{r}','Color', [0.9 0.525 0.198])


% Connection from single lHRN to HDNs varing with simulation
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 4.4 2.2 0.5]);

W_HR_HD_l_trial = cat(3,W_HR_HD_l_learn(:,:,1:(end-1)),W_HR_HD_l_probe);

W_HR_HD_l_select = squeeze(W_HR_HD_l_trial(:,16,1:10:end));
imagesc(W_HR_HD_l_select,[0,0.3])
hold on

line_x = [0,81];
line_y = [32.5,32.5];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5); % HDN in 180°
hold on

line_x = [4.5,4.5];
line_y = [-80,80];
plot(line_x,line_y,'Color',[1 1 1],'LineWidth',0.5); % line indicating the start point of probe phase


set(gca,'ydir','normal')
ylabel('HDN (°)','position',[-4.5 32.5]);
xticks([0.5 9.5 14.5 19.5 24.5 29.5 34.5 39.5 44.5])
yticks([0.5 32.5 64.5])
set(gca,'XTickLabel',{'','','','',''})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on






% Connection from single lHRN to HDNs varing with simulation
subplot(12,16,1);
set(gca,'unit','inch','position',[1.4 3.8 2.2 0.5]);

W_HR_HD_r_trial = cat(3,W_HR_HD_r_learn(:,:,1:(end-1)),W_HR_HD_r_probe);

W_HR_HD_r_select = squeeze(W_HR_HD_r_trial(:,16,1:10:end));
imagesc(W_HR_HD_r_select,[0,0.3])
hold on

line_x = [0,81];
line_y = [32.5,32.5];
plot(line_x,line_y,'--','Color',[1 0 0],'LineWidth',1.5); % HDN in 180°
hold on

line_x = [4.5,4.5];
line_y = [-80,80];
plot(line_x,line_y,'Color',[1 1 1],'LineWidth',0.5); % line indicating the start point of probe phase

set(gca,'ydir','normal')
xlabel('Block','position',[25 -25]);
ylabel('HDN (°)','position',[-4.5 32.5]);
xticks([0.5 4.5 9.5 14.5 19.5 24.5 29.5 34.5 39.5 44.5])
yticks([0.5 32.5 64.5])
set(gca,'XTickLabel',{'0','Stim.','1','2','3','4','5','6','7','8'})
set(gca,'YTickLabel',{'0','180','360'})
set(gca,'XTickLabelRotation',0);
set(gca,'ticklength',[0.01 0.0]);
set(gca,'tickdir','out');
set(gca,'Fontsize',8);
box off
ax2 = axes('unit','inch','Position',get(gca,'Position'),'XAxisLocation','top','YAxisLocation','right','Color','none','XColor','k','YColor','k');
set(ax2,'linewidth',0.5)
set(ax2,'YTick',[]);
set(ax2,'XTick',[]);
box on
c = colorbar;
c.Position(1) = 6.8/8.5+0.01-0.38;
c.Position(2) = 4.4/11;
c.Position(3) = 0.015;
cticks_1 = ([0 1.0]);
set(c,'YTick',cticks_1)
set(c,'YTickLabel',{'0','0.3'})
annotation('textbox',[3.55/8.5+0.005,5.0/11,0.2,0.008],'EdgeColor','none','FontSize',8,'String','\itW')

% simulation design
subplot(13,5,1);
set(gca,'unit','inch','position',[1.2 8.9 5.11*1.1 0.96*1.1]);
simulation = imread('Setup-1-3.png');
imshow(simulation)

% plastic proccess
subplot(13,5,11);
set(gca,'unit','inch','position',[1.0 6.7 3.42 2.1]);
plastic = imread("Setup-2-4.png");
imshow(plastic)


%%%
%%% Labels
%%%

label_a = annotation('textbox',[0.13,0.87,0.2,0.05],'EdgeColor','none','String','a');
label_a.FontSize = 11;
label_a.FontWeight ='bold';

label_b = annotation('textbox',[0.13,0.765,0.2,0.05],'EdgeColor','none','String','b');
label_b.FontSize = 11;
label_b.FontWeight ='bold';

label_c = annotation('textbox',[0.13,0.53,0.2,0.05],'EdgeColor','none','String','c');
label_c.FontSize = 11;
label_c.FontWeight ='bold';

label_d = annotation('textbox',[0.48,0.765,0.2,0.05],'EdgeColor','none','String','d');
label_d.FontSize = 11;
label_d.FontWeight ='bold';

label_e = annotation('textbox',[0.48,0.53,0.2,0.05],'EdgeColor','none','String','e');
label_e.FontSize = 11;
label_e.FontWeight ='bold';

label_f = annotation('textbox',[0.13,0.42,0.2,0.05],'EdgeColor','none','String','f');
label_f.FontSize = 11;
label_f.FontWeight ='bold';

label_g = annotation('textbox',[0.48,0.42,0.2,0.05],'EdgeColor','none','String','g');
label_g.FontSize = 11;
label_g.FontWeight ='bold';


% label_h = annotation('textbox',[0.55,0.435,0.2,0.05],'EdgeColor','none','String','H');
% label_h.FontSize = 11;
% label_h.FontWeight ='bold';

exportgraphics(gcf, 'figure_4.pdf', 'ContentType', 'vector');
% print('figure_4.png', '-dpng', '-r1200');
%print('figure_4.pdf', '-dpdf', '-r600');
%print('myfigure_300dpi-5.png', '-dpng', '-r300');
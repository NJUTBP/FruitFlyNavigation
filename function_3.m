function F = function_3
    F.change_range = @change_range;
    F.gaussian_connection = @gaussian_connection;
    F.cal_stimulation = @cal_stimulation;
    F.block_calculate = @block_calculate;
    F.ring_activity = @ring_activity;
    F.vel_input = @vel_input;
    F.ds = @ds;
    F.Sigmoid_s = @Sigmoid_s;
    F.nonlinear_pla_HR_HD = @nonlinear_pla_HR_HD;
    F.linear_pla_HR_HD = @linear_pla_HR_HD;
    F.linear_pla_R_HD = @linear_pla_R_HD;
    F.cue_expose_assess = @cue_expose_assess;
    F.v_trans = @v_trans;
    F.neuron_indice = @neuron_indice;
    F.popuation_vector = @popuation_vector;
    F.error_in_slide_window = @error_in_slide_window;
    F.error_in_slide_window_cue_exposure_in_dark = @error_in_slide_window_cue_exposure_in_dark;
    F.ErrorBlock = @ErrorBlock;
    F.ErrorBlock_cue_exposure = @ErrorBlock_cue_exposure;
    F.data_select_time = @data_select_time;
    F.ScheduleBlocks = @ScheduleBlocks;
    F.changing_rate_calculate = @changing_rate_calculate;
    F.binned_mean = @binned_mean;
    F.binned_v_cal = @binned_v_cal;
    F.linear_fitting = @linear_fitting;
    F.cut_block = @cut_block;
    F.remove_cue = @remove_cue;
    F.linear_fitting_wind = @linear_fitting_wind;
    F.cal_2d_bin_average = @cal_2d_bin_average;
    F.cal_FWHM = @cal_FWHM;
    F.shr_at_PVA = @shr_at_PVA;
    F.connection_shift = @connection_shift;
    
    
end


%%%Computing toolbox


% change periodic data to range [a,b)
function[x] = change_range(x_0,a,b,period)
if abs(a-b) ~=period
    print('wrong range')
else
    x = x_0;
    x(x_0<a) = x_0(x_0<a) + (fix( (a- x_0(x_0<a)) /period)+1)*period;
    x(x_0>=b) = x_0(x_0>=b) -(fix( (x_0 (x_0>=b)-b) /period )+1)*period;
end
end



%%% Connection formation


% gaussian connection
function W = gaussian_connection(W_a,W_b,sigma,n)

x = ((1:n)-1)/n*2*pi-pi;% neuron index

W_1 = W_b +(W_a - W_b)*exp(-(abs(x).^2)/(2*sigma*sigma));%connection for single neuron
W_2 = circshift(W_1,[0,n/2]);

W = toeplitz(W_2);%connection matrix
end




%%% Stimulation

% calculation stimulation input with specific stimulation position 
function [stimulation] = cal_stimulation(stimulation_position,neuron_number,angular_positon_0,stimulated_neuron_num,stimulation_input)
sti_num = size(stimulation_position,2);
indice = neuron_indice(neuron_number,angular_positon_0)*180/pi;
stimulation = zeros(neuron_number,sti_num);
for i  = 1:1:sti_num
    offset = indice-stimulation_position(1,i);
    offset = change_range(offset,-180,180,360);
    distance = abs(offset);
    [~,idx] = sort(distance);
    stimulation(idx(1:stimulated_neuron_num),i) = stimulation_input;
end
end





%%% Run

% block calculate
% in which block and the rest time in this block
function [block,t_rest,state] = block_calculate(t,dt,t_block,t_visual_cue)
% state = 'visual cue' or 'darkness'
% t:runtime;  dt:time step;  t_block:time of 1 block;  t_visual_cue: simulation time with visual cue
block = fix((t-dt)/t_block)+1;
t_rest = t-(block-1)*t_block;
if t_rest<=t_visual_cue
    state = 'visual cue';
else
    state = 'darkness';
end
end



% Ring Neuron activity
function [s] = ring_activity(n,kappa,mu,state)
x = ((1:n)*2*pi/n);%preferred angle
if strcmpi(state,'darkness')
    s = zeros(n,1);
elseif strcmpi(state,'visual cue')
    s = (exp(kappa*cos(x-mu))/exp(kappa))';
end

end




% velocity input
function[input] = vel_input(input_max,sat,v_0,v,n_hr)
input = zeros(n_hr,size(v,2));

% rHRNs sensitive to CW rotation and lHRNs sensitive to CCW rotation
% v>0 for CCW rotation
input_r = input_max./(1+ exp(-sat*(-v-v_0)));
input_l = input_max./(1+ exp(-sat*(v-v_0))); 

input(1:2:n_hr-1,:) =repmat(input_r(1,:),n_hr/2,1);% rHRNs:odd indice
input(2:2:n_hr,:) = repmat(input_l(1,:),n_hr/2,1); %lHRNs:even indice
input(input<0) = 0;

end



% ds/dt 
% neuron activity update
function[ds_dt] = ds(s,dt,tau,input)
input(input<0)=0;
ds_dt = dt/tau*(-s + (1-s).*input);
end





%%% Plasticity

% nonlinear measurement of neuron activity
function [f] = Sigmoid_s(s,B,s_0)
f = 1./(1+ exp(-B*(s-s_0)));
end

% plasticity in connection form HRNs to HDNs

% nonlinear(sigmoid) plasticity rule applying from HRNs to HDNs
function[dW] = nonlinear_pla_HR_HD(s_hr,s_hd,ita,B_HR,B_HD,S_HR_0,S_HD_0,W_max,dt,W)
f_HR = Sigmoid_s((s_hr'),B_HR,S_HR_0); % nonlinear measurement of HRNs
f_HD = Sigmoid_s((s_hd),B_HD,S_HD_0); % nonlinear measurement of HDNs
dW =  dt * ita * f_HR .* (W_max*f_HD - W );
end

% linear plasticity rule applying from HRNs to HDNs
function[dW] = linear_pla_HR_HD(s_hr,s_hd,ita,B_HR,S_HR_0,S_HD_0,W_max,dt,W)
f_HR = Sigmoid_s((s_hr'),B_HR,S_HR_0); % nonlinear measurement of HRNs
f_HD = s_hd/S_HD_0; % linear measurement of HDNs
dW =  dt * ita * f_HR .* (W_max*f_HD - W );
end

% plasticity in connection form HRNs to HDNs
function[dW] = linear_pla_R_HD(s_r,s_hd,ita,B_R,S_R_0,S_HD_0,W_max,dt,W)
f_R = Sigmoid_s((s_r'),B_R,S_R_0);
f_HD = 1-s_hd/S_HD_0;
f_HD(f_HD<0) = 0;
dW = dt * ita * f_R .*(W_max*f_HD - W);

end



%%% Environment setting

% cue expose in darkness in wind expose environment
function[mu,state,cue_in_dark] = cue_expose_assess(env,state,mu_0,t_rest,t_visual_cue,cue_position_num,cue_time,cue_interval)
cue_step = 2*pi/cue_position_num;
cue_in_dark = 0;
mu = mu_0;

if strcmpi(state,'darkness') & strcmpi(env,'wind exposure')
    t_dark_time = t_rest-t_visual_cue;
    if rem(t_dark_time,cue_interval)<= cue_time
        cue_in_dark = 1;
        state = 'visual cue';
        mu = fix(t_dark_time/cue_interval)*cue_step;
    end
end

end


% v translation

function[v,v_cue] = v_trans(v_0,env,g_re,g_dis_l,g_dis_r,v_wind,cue_in_dark,heading)
v = v_0;
v_cue = zeros(size(v));
if strcmpi(env,'reversed visual cue')
    v_cue = v * g_re;
elseif strcmpi(env,'turning disable')
    v_cue(v>=0) = v(v>=0) * g_dis_l;
    v_cue(v<0) = v(v<0) * g_dis_r;
elseif strcmpi(env,'wind exposure')
    if cue_in_dark
        v = 0;
        v_cue = 0;
    else
        v_cue(v>=0) = v(v>=0) + cos(pi/2 + heading(v>=0)*pi/180)*v_wind;
        v_cue(v_cue<0 & v>=0) = 0;
        v_cue (v<0)  = v(v<0)  - cos(pi/2 - heading(v<0) *pi/180)*v_wind;
        v_cue(v_cue>0 & v<0 ) = 0;
    end
end

end





%%% Data Calculation

% data select
% select data_0 in time window:(start_time,end_time]
function data = data_select_time(data_0,start_time,end_time,dt_record,time_layoout)
% time layout: column or row
if strcmpi(time_layoout,'column')
    data = data_0(:,(start_time/dt_record+2):(end_time/dt_record+1));
elseif strcmpi(time_layoout,'row') 
    data = data_0((start_time/dt_record+2):(end_time/dt_record+1),:);
end
end


% block schedule
% start and end time of simulation with or without visual cue for each block
function [light_t,dark_t] = ScheduleBlocks(block_num,t_block,t_visual_cue)
% t_block: time of each block; t_visual cue: time of simulation with visual cue
light_t = zeros(block_num,2);
dark_t  = zeros(block_num,2);
% first column for start time, second column for end time

for i = 1:1:block_num
    light_t(i,1) = (i-1)*t_block;
    light_t(i,2) = (i-1)*t_block + t_visual_cue;
    dark_t(i,1) = (i-1)*t_block + t_visual_cue;
    dark_t(i,2) = i*t_block;
end
end


% neuron index
function [idx] = neuron_indice(neuron_number,angular_positon_0)
idx = (2*pi/neuron_number)*(0:1:neuron_number-1) + angular_positon_0;
end



% Rayleigh vector
% population vector of HDNs, lHRNs, rHRNs
% Connection shift of W_R_HD and W_HR_HD
function pv = popuation_vector(data,neuron_number,angular_positon_0,neuron_index_layout)
% data: neuron activity of HDNs or HRNS; W_R_HD or W_HR_HD;

% angular_position_0: the angular position of the first neuron

% neuron_index_layout: column or row
% for connection shift, neuron index layout is for post-synaptic neuron type

angular_positon = neuron_indice(neuron_number,angular_positon_0);
% index of neuron

if strcmpi(neuron_index_layout,'column')
    X = (cos(angular_positon)).*data;
    Y = (sin(angular_positon)).*data;
    sumx = sum(X,2);
    sumy =sum(Y,2);
    
elseif strcmpi(neuron_index_layout,'row') 
    X = (cos(angular_positon)').*data;
    Y = (sin(angular_positon)').*data;
    sumx = sum(X);
    sumy =sum(Y);
end

pv = atan2(sumy,sumx)*180/pi;
pv = change_range(pv,0,360,360); % head direction [0,360)

end



% error in slide window
function [error,error_std] = error_in_slide_window(t_window,t_step,t_start,t_end,error_cum)
% t_window:slideing window; t_step:step time; t_star,t_end:satr and end time of error calculation
% error_cum:the cumulative error

i = 0; % step index
error_sw = zeros(((t_end-t_start-t_window)/t_step+1),1); % error in sliding window
for index = (t_start/t_step+1):1:((t_end-t_window)/t_step+1)
    i = i+1;
    error_sw(i,1) = error_cum(1,(index+t_window/t_step))-error_cum(1,index);
end
error_sw = change_range(error_sw,-180,180,360);
error = mean(abs(error_sw));
error_std = std(abs(error_sw));
end

function [error,error_std] = error_in_slide_window_cue_exposure_in_dark(t_window,t_step,t_start,t_block,t_visual_cue,cue_interval,cue_time,error_cum)
% t_window:slideing window; t_step:step time; t_star,t_end:satr and end time of error calculation
% error_cum:the cumulative error
exposure_num = fix((t_block-t_visual_cue)/cue_interval);
[~,exposure_t_in_block] = ScheduleBlocks(exposure_num,cue_interval,cue_time);
exposure_t = t_start+ exposure_t_in_block;
error_sw = zeros(((exposure_t(1,2)-exposure_t(1,1)-t_window)/t_step+1),exposure_num); % error in sliding window
for j = 1:1:exposure_num
    i = 0; % step index
    t_start_interval = exposure_t(j,1);
    t_end_interval = exposure_t(j,2);
    for index = (t_start_interval/t_step+1):1:((t_end_interval-t_window)/t_step+1)
        i = i+1;
        error_sw(i,j) = error_cum(1,(index+t_window/t_step))-error_cum(1,index);
    end
end
error_sw = change_range(error_sw,-180,180,360);
error_sw = reshape(error_sw,1,[]);
error = mean(abs(error_sw));
error_std = std(abs(error_sw));
end



% slide-window error in each block 
% the mean and std of absolute error with in sliding windows during different period of each block
function[err_sw_light,err_sw_dark,err_sw_std_light,err_sw_std_dark] = ErrorBlock(t_window,t_step,light_scheduleBlocks,dark_scheduleBlocks,error_cum)

light_scheduleBlocks(1,1) = 10; %remove first 10-s data

block_num = size(light_scheduleBlocks,1);

err_sw_light = zeros(block_num,1); 
err_sw_dark = zeros(block_num,1);
err_sw_std_light = zeros(block_num,1);
err_sw_std_dark = zeros(block_num,1);
% the mean and std of absolute error with in sliding windows during different period of each block


for i = 1:1:block_num
    light_t_start = light_scheduleBlocks(i,1);
    light_t_end= light_scheduleBlocks(i,2); % start and end time
    [err_sw_light(i,1),err_sw_std_light(i,1)] = error_in_slide_window(t_window,t_step,light_t_start,light_t_end,error_cum);

    dark_t_start = dark_scheduleBlocks(i,1);
    dark_t_end= dark_scheduleBlocks(i,2); % start and end time
    [err_sw_dark(i,1),err_sw_std_dark(i,1)] = error_in_slide_window(t_window,t_step,dark_t_start,dark_t_end,error_cum);

end
end




% slide-window error in each block 
% the mean and std of absolute error with in sliding windows during different period of each block
function[err_sw_dark,err_sw_std_dark] = ErrorBlock_cue_exposure(t_window,t_step,dark_scheduleBlocks,t_block,t_visual_cue,cue_interval,cue_time,error_cum)


block_num = size(dark_scheduleBlocks,1);

err_sw_dark = zeros(block_num,1);
err_sw_std_dark = zeros(block_num,1);
% the mean and std of absolute error with in sliding windows during different period of each block


for i = 1:1:block_num
    dark_t_start = dark_scheduleBlocks(i,1);
    [err_sw_dark(i,1),err_sw_std_dark(i,1)] = error_in_slide_window_cue_exposure_in_dark(t_window,t_step,dark_t_start,t_block,t_visual_cue,cue_interval,cue_time,error_cum);

end
end


% the changing rate of the head direction or heading representation
% whole trial
function [v_light,v_dark] = changing_rate_calculate(x,light_scheduleBlocks,dark_scheduleBlocks,dt_record,time_window,t_visual_cue,t_block)
block_num = size(light_scheduleBlocks,1);
v_size_light = (t_visual_cue-time_window)/dt_record;
v_size_dark = (t_block-t_visual_cue-time_window)/dt_record; % size of changing rate in each block 

v_light = zeros(block_num,v_size_light); 
v_dark = zeros(block_num,v_size_dark);% row: each block;   column: changing rate of each block

window_step = fix(time_window/dt_record); % time window

for i = 1:1:block_num
    %select data in specific block
    x_select_light =  data_select_time(x,light_scheduleBlocks(i,1),light_scheduleBlocks(i,2),dt_record,'column');
    x_select_dark =  data_select_time(x,dark_scheduleBlocks(i,1),dark_scheduleBlocks(i,2),dt_record,'column');
    % with visual cue
    for j = 1:1:v_size_light
        angular_change = x_select_light(j+window_step)-x_select_light(j);
        angular_change = change_range(angular_change,-180,180,360);
        v_light(i,j) = angular_change/time_window;
    end
    % darkness
    for j = 1:1:v_size_dark
        angular_change = x_select_dark(j+window_step)-x_select_dark(j);
        angular_change = change_range(angular_change,-180,180,360);
        v_dark(i,j) = angular_change/time_window;
    end
    
end
end



% mean 'b' in the bins of 'a'
function [std_b_by_a,mean_b_by_a] = binned_mean(a,b,range)
% the number of bins
range_num = size(range,1)*size(range,2)-1;

mean_b_by_a = zeros(1,range_num); 
std_b_by_a = zeros(1,range_num); 
for i = 1:1:range_num
    binned_b =  b(a>=range(i) & a< range(i+1));
    mean_b_by_a(1,i) = mean(binned_b);
    std_b_by_a(1,i) = std(binned_b);
end
end



% the mean changing rate of heading representation(v_pva) in the changing rate of head direction(v) bins 
function [mean_v] = binned_v_cal(v,v_pva,range,block_num)
range_num = size(range,1)*size(range,2)-1;
mean_v = zeros(block_num,range_num);
% calculated in different blocks
for j = 1:1:block_num
    a_block = v(j,:);
    b_block = v_pva(j,:);
    [~,mean_v(j,:)] = binned_mean(a_block,b_block,range);
end

end



% linear fitting of the changing rate of the heading representation and head direction
function [linear_k,linear_b,r2] = linear_fitting(a,b,range_min,range_max,block_num)
% a,b are the output of function 'changing_rate_calculate'
% select v in [range_min, range_max)

linear_k = zeros(block_num,1);
linear_b = zeros(block_num,1);
r2 = zeros(block_num,1);

% calculation of different blocks
for j = 1:1:block_num
    a_block = a(j,:);
    b_block = b(j,:);
    a_range =  a_block(a_block>=range_min & a_block< range_max);
    b_range =  b_block(a_block>=range_min & a_block< range_max);
    [para,structure] = polyfit(a_range,b_range,1);
    linear_k(j,1) = para(1);
    linear_b(j,1) = para(2);
    r2(j,1) = structure.('rsquared');
end
end






function [cut_data_light,cut_data_dark] = cut_block(data,light_scheduleBlocks,dark_scheduleBlocks,dt_record,time_window,t_visual_cue,t_block)
block_num = size(light_scheduleBlocks,1);
size_light = (t_visual_cue-time_window)/dt_record;
size_dark = (t_block-t_visual_cue-time_window)/dt_record; % size of changing rate in each block 

cut_data_light = zeros(block_num,size_light); 
cut_data_dark = zeros(block_num,size_dark);% row: each block;   column: changing rate of each block


for i = 1:1:block_num
    %select data in specific block
    data_select_light =  data_select_time(data,light_scheduleBlocks(i,1),light_scheduleBlocks(i,2),dt_record,'column');
    data_select_dark =  data_select_time(data,dark_scheduleBlocks(i,1),dark_scheduleBlocks(i,2),dt_record,'column');
    % with visual cue
    cut_data_light(i,:) = data_select_light(1:(end-1));
    cut_data_dark(i,:) = data_select_dark(1:(end-1));
    
end
end


function [cleaned_data] = remove_cue(rawdata,t,cued_t,block_num)
cleaned_data = zeros(size(rawdata));
for i = 1:1:block_num
    rawdata_oneblock = rawdata(i,:);
    t_oneblock = t(i,:);
    cued_t_oneblock = cued_t(i,:);

    rawdata_oneblock(t_oneblock==cued_t_oneblock) = [];
    size_cleaned_data = size(rawdata_oneblock,2);

    cleaned_data(i,1:1:size_cleaned_data) = rawdata_oneblock;
end
cleaned_data(:,size_cleaned_data+1:end) = [];

end







function [linear_k,linear_b,r2] = linear_fitting_wind(a,b,heading,range_heading,range_min,range_max,block_num)
% a,b are the output of function 'changing_rate_calculate'
% select v in [range_min, range_max)

range_n_heading = size(range_heading,1)* size(range_heading,2)-1;

linear_k = zeros(block_num,range_n_heading);
linear_b = zeros(block_num,range_n_heading);
r2 = zeros(block_num,range_n_heading);

% calculation of different blocks
for j = 1:1:block_num
    a_block = a(j,:);
    b_block = b(j,:);
    heading_block = heading(j,:);
    for i = 1:1:range_n_heading
        a_block_select = a_block(heading_block>range_heading(i) & heading_block<range_heading(i+1));
        b_block_select = b_block(heading_block>range_heading(i) & heading_block<range_heading(i+1));
        a_range =  a_block_select(a_block_select>=range_min & a_block_select< range_max);
        b_range =  b_block_select(a_block_select>=range_min & a_block_select< range_max);
        [para,structure] = polyfit(a_range,b_range,1);
        linear_k(j,i) = para(1);
        linear_b(j,i) = para(2);
        r2(j,i) = structure.('rsquared');
    end
end
end

% calculated average cal_data in heading and v bins
% like tuning curves of HR neurons
function [data_std,average] = cal_2d_bin_average(heading,v,cal_data,range_heading,range_v,start_time,end_time,dt_record)
% select data in time window [start_time, end_time)
heading = data_select_time(heading,start_time,end_time,dt_record,'column');
v = data_select_time(v,start_time,end_time,dt_record,'column');
cal_data = data_select_time(cal_data,start_time,end_time,dt_record,'column');

% the number of head direction bins
range_n_heading = size(range_heading,1)* size(range_heading,2)-1;

% the number of velocity bins
range_n_v = size(range_v,1)*size(range_v,2)-1;

average = zeros(size(cal_data,1),range_n_heading,range_n_v);
data_std= zeros(size(cal_data,1),range_n_heading,range_n_v);

for index = 1:1:size(cal_data,1) % calculate for each HRN
    data_index = cal_data(index,:);
    for i = 1:1:range_n_heading % for each head direction bin
        binned_data = data_index(heading>=range_heading(i)& heading<range_heading(i+1));
        binned_v = v(heading>=range_heading(i)& heading<range_heading(i+1));
        [data_std(index,i,:),average(index,i,:)] = binned_mean(binned_v,binned_data,range_v);
    end
end
data_std = squeeze(data_std);
average = squeeze(average);
end



% calculation of the full width at half maximum W_f of HDNs
function [W_f,W_f_mean,W_f_std] = cal_FWHM(x,start_time,end_time,dt_record)

% select HDNs activity in specific time window
x = data_select_time(x,start_time,end_time,dt_record,'column'); 

time_step = size(x,2);
W_f = zeros(1,time_step);

% FWHM at each time point
for i = 1:1:time_step
    x_i = x(:,i);
    x_i_max = max(x_i);
    W_f(1,i) = size((find(x_i>=(x_i_max/2))),1)/64*360;
end

W_f_mean = mean(W_f);
W_f_std =std(W_f);

end



% neuron activity of HRN at the PVA-estimated angle
function[s_select] = shr_at_PVA(neuron_number,angular_positon_0,pva,s_hr)
angular_positon = (360/neuron_number)*(0:1:neuron_number-1) + angular_positon_0; % angular position of HRNs 
angular_distance = angular_positon'-pva; % distance from PVA to HRNs' position
[~,min_index] = min(abs(angular_distance));
[row,col] = size(s_hr);
indices = sub2ind([row,col],min_index,1:col);% select the minimal distance for each PVA point
s_select = s_hr(indices);
end



% Connection shift
function [cs] = connection_shift(W,post_neuron_number,post_neuron_index_0,pre_neuron_number, pre_neuron_index_0,post_neuron_layout)
pv_w = squeeze(popuation_vector(W,post_neuron_number,post_neuron_index_0, post_neuron_layout)); % connected position
indice = neuron_indice(pre_neuron_number,pre_neuron_index_0)*180/pi; % neuron index 
cs = pv_w-indice';
cs = change_range(cs,-180,180,360);% connection shift
end
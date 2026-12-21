%%% import parameters
run('parameters.m')

%%% import function
F = function_1();


%%% Connection
% from Ring neurons to HDNs
W_R_HD= F.gaussian_connection(a_vis,b_vis,sigma_vis,n_r);

% recurrent connection between HDNs 
W_rec= F.gaussian_connection(a_rec,b_rec,sigma_rec,n_hd);
% from HRNs to HDNs
W_HR_HD = F.HRD_connect(f_rd,n_hd,rd_shift,connected_num);


%%% Initialization
% Neuron activity
s_hd = ones(n_hd,1)*0.1; % HDNs
s_hr = ones(n_hr,1)*0.1; % HRNs

mu = pi; % initial position of visual cue, mu_cue^n in the paper
heading = mu/pi*180; % initial head direction 


% velocity
v_record = importdata('..\record_v.mat');% v data
v = v_record(1,1);



%%% Record

n_record = T/dt_record+1; % T:simulation time
record_hd = zeros(n_hd,n_record);
record_hr = zeros(n_hr,n_record);
record_heading = zeros(1,n_record);
record_t = zeros(1,n_record);
record_v = zeros(1,n_record);
record_i = 1;


%%% Run
for t = 0:dt:T

    [block,t_rest,state] = F.block_calculate(t,dt,t_block,t_visual_cue);

    s_r = F.ring_activity(n_r,kappa,mu,state);% Ring neurons

    %%% Input

    % velocity input to HR
    input_vel_HR = F.vel_input(input_vel_max,sat,v_0,v,n_hr);

    % R to HD
    input_R_HD = -W_R_HD*s_r; 
    if strcmpi(state,'darkness')
        input_R_HD = -1*ones(64,1);
    end

    % HR to HD
    input_HR_HD = W_HR_HD*s_hr;

    % HD to HD
    input_rec = W_rec*s_hd;


    % HD to HR
    input_HD_HR = W_HD_HR * s_hd;


    %%% update
    ds_hr = F.ds(s_hr,dt,t_hr,(input_HD_HR + input_vel_HR + I_Back_HR));
    ds_hd = F.ds(s_hd,dt,t_hd,(input_rec + input_HR_HD + input_R_HD + I_Back_HD));


    %%% STEP 2
    s_hd_2 = s_hd + ds_hd;
    s_hr_2 = s_hr + ds_hr;

    % HR to HD
    input_HR_HD = W_HR_HD*s_hr_2;

    % HD to HD
    input_rec = W_rec*s_hd_2;


    % HD to HR
    input_HD_HR = W_HD_HR * s_hd_2;

    % STEP 2 update
    ds_hr_2 = F.ds(s_hr_2,dt,t_hr,(input_HD_HR + input_vel_HR + I_Back_HR));
    ds_hd_2 = F.ds(s_hd_2,dt,t_hd,(input_rec + input_HR_HD + input_R_HD + I_Back_HD));

    s_hd = s_hd + (ds_hd+ds_hd_2)/2;
    s_hr = s_hr + (ds_hr+ds_hr_2)/2;


    %%% Record
    if mod(t,dt_record)==0
        record_hd(:,record_i) = s_hd;
        record_hr(:,record_i) = s_hr;
        record_t(:,record_i) = t;
        record_heading(1,record_i) = heading;
        record_v(1,record_i) = v;
        record_i = record_i+1;    
    end


    %%% next step 

    
    % v
    v_count = fix(t_rest/dt) + 1;
    v = v_record(v_count,block);
    v_rad = v/360*2*pi;

    % heading and visual cue
    mu = mu + v_rad*dt;  % v_cue^n = -v_cue = v

    heading = heading + v*dt;
    heading = F.change_range(heading,0,360,360); % head direction [0,360)

    if mod(t,50)==0
        fprintf('current block: %d\n', block);
        fprintf('time: %.1f\n', t_rest);
    end


end
save('record.mat','record_hd','record_hr','record_t','record_heading','record_v')
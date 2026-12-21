%%% import parameters
run('parameters.m')

%%% import function
F = function_2();

%%% Connection
% from Ring neurons to HDNs
W_R_HD= F.gaussian_connection(a_vis,b_vis,sigma_vis,n_r);

% recurrent connection between HDNs 
W_rec= F.gaussian_connection(a_rec,b_rec,sigma_rec,n_hd);
% from HRNs to HDNs
W_HR_HD = ones(n_hd,n_hr)*f_rd;

% velocity
v_record = importdata('..\record_v.mat');% v data

%%


%%% Pre learning

% Neuron activity
s_hd = ones(n_hd,1)*0.1; % HDNs
s_hr = ones(n_hr,1)*0.1; % HRNs

mu = pi; % initial position of visual cue, mu_cue^n in the paper
heading = mu/pi*180; % initial head direction 

v = v_record(1,1); %initial v

%%% Record

n_record_0 = t_block/dt_record+1; % 1 block simulation
record_hd_0 = zeros(n_hd,n_record_0);
record_hr_0 = zeros(n_hr,n_record_0);
record_heading_0 = zeros(1,n_record_0);
record_t_0 = zeros(1,n_record_0);
record_v_0 = zeros(1,n_record_0);
record_i_0 = 1;

for t = 0:dt:t_block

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
        record_hd_0(:,record_i_0) = s_hd;
        record_hr_0(:,record_i_0) = s_hr;
        record_t_0(:,record_i_0) = t;
        record_heading_0(1,record_i_0) = heading;
        record_v_0(1,record_i_0) = v;
        record_i_0 = record_i_0+1;    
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
        fprintf('pre-learning\n');
        fprintf('time: %.1f\n', t_rest);
    end


end
save('record_pre_learning.mat','record_hd_0','record_hr_0','record_t_0','record_heading_0','record_v_0')

%%

%%% Learning

% Neuron activity
s_hd = ones(n_hd,1)*0.1; % HDNs
s_hr = ones(n_hr,1)*0.1; % HRNs

mu = pi; % initial position of visual cue, mu_cue^n in the paper
heading = mu/pi*180; % initial head direction 

v = v_record(1,1); %initial v



%%% Record

n_record = T/dt_record+1; % 1 block simulation
record_hd = zeros(n_hd,n_record);
record_hr = zeros(n_hr,n_record);
record_heading = zeros(1,n_record);
record_t = zeros(1,n_record);
record_v = zeros(1,n_record);
record_i = 1;

n_W_record = T/dt_W_record+1;
W_HR_HD_record = zeros(n_hd,n_hr,n_W_record);
record_i_W = 1;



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
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        dW_HR_HD = F.nonlinear_pla_HR_HD(s_hr,s_hd,ita_vel,B_HR,B_HD,s_HR_0,s_HD_vel_0,W_HR_HD_max,dt,W_HR_HD);
    elseif strcmpi(pla_type_HR_HD, 'linear')
        dW_HR_HD = F.linear_pla_HR_HD(s_hr,s_hd,ita_vel,B_HR,s_HR_0,s_HD_vel_linear_0,W_HR_HD_max,dt,W_HR_HD);
    end


    %%% STEP 2
    s_hd_2 = s_hd + ds_hd;
    s_hr_2 = s_hr + ds_hr;
    W_HR_HD_2 = W_HR_HD + dW_HR_HD;

    % HR to HD
    input_HR_HD = W_HR_HD_2*s_hr_2;

    % HD to HD
    input_rec = W_rec*s_hd_2;


    % HD to HR
    input_HD_HR = W_HD_HR * s_hd_2;

    % STEP 2 update
    ds_hr_2 = F.ds(s_hr_2,dt,t_hr,(input_HD_HR + input_vel_HR + I_Back_HR));
    ds_hd_2 = F.ds(s_hd_2,dt,t_hd,(input_rec + input_HR_HD + input_R_HD + I_Back_HD));
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        dW_HR_HD_2 = F.nonlinear_pla_HR_HD(s_hr_2,s_hd_2,ita_vel,B_HR,B_HD,s_HR_0,s_HD_vel_0,W_HR_HD_max,dt,W_HR_HD_2);
    elseif strcmpi(pla_type_HR_HD, 'linear')
        dW_HR_HD_2 = F.linear_pla_HR_HD(s_hr_2,s_hd_2,ita_vel,B_HR,s_HR_0,s_HD_vel_linear_0,W_HR_HD_max,dt,W_HR_HD_2);
    end


    s_hd = s_hd + (ds_hd+ds_hd_2)/2;
    s_hr = s_hr + (ds_hr+ds_hr_2)/2;
    W_HR_HD = W_HR_HD + (dW_HR_HD+dW_HR_HD_2)/2;


    %%% Record
    if mod(t,dt_record)==0
        record_hd(:,record_i) = s_hd;
        record_hr(:,record_i) = s_hr;
        record_t(:,record_i) = t;
        record_heading(1,record_i) = heading;
        record_v(1,record_i) = v;
        record_i = record_i+1;    
    end

    if mod(t,dt_W_record)==0
       W_HR_HD_record(:,:,record_i_W) = W_HR_HD;
       record_i_W = record_i_W + 1;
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

if strcmpi(pla_type_HR_HD, 'Sigmoid')
    save('record.mat','record_hd','record_hr','record_t','record_heading','record_v')
    save('W_HR_HD_record.mat','W_HR_HD_record')
    save('../W_HR_HD_0_new.mat','W_HR_HD')
elseif strcmpi(pla_type_HR_HD, 'linear')
    save('record_lin.mat','record_hd','record_hr','record_t','record_heading','record_v')
    save('W_HR_HD_record_lin.mat','W_HR_HD_record')
    save('../W_HR_HD_0_new_lin.mat','W_HR_HD')
end

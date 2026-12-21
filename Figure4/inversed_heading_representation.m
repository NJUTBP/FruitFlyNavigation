%%% import parameters
run('parameters.m')

%%% import function
F = function_4();

%%% Connection
% from Ring neurons to HDNs
W_R_HD= importdata('..\W_R_HD_0.mat');% W_HR_HD after the simulation "Pinning offset shift"
%W_R_HD = importdata('..\W_R_HD_0_new.mat'); % the data after simulation

% recurrent connection between HDNs 
W_rec= F.gaussian_connection(a_rec,b_rec,sigma_rec,n_hd);

% from HRNs to HDNs
W_HR_HD = importdata('..\W_HR_HD_0.mat');% W_HR_HD after the simulation "Formation of velocity input connection pattern"
%W_HR_HD = importdata('..\W_hrd_0_new.mat'); % the data after simulation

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



if strcmpi(stimulate_type,'continued')
    v = v_record(1,1); %initial v
    mu = pi;
    heading = mu*180/pi;
    stimulation_position  = heading;
    stimulation_position = F.change_range(stimulation_position,0,360,360);
    % initial stimulation position = heading direction
elseif strcmpi(stimulate_type,'shifted')
    v = 0; 
    %%% Stimulations
    % 16 pairs of cue and stimulation
    mu_stim = (0:2*pi/sti_num:(2*pi*(sti_num-1)/sti_num));% 8 cue positions
    stimulation_positions = -mu_stim*180/pi ;
    stimulation_positions = F.change_range(stimulation_positions,0,360,360);% 8 stimulation positions

    stimulations = F.cal_stimulation(stimulation_positions,n_hd,2*pi/n_hd,sti_neuron_num, I_sti);% 8 stimulation inputs

    sti_idx = 0;% which pair of cue and stimulation
end








%%% Record

n_record_learn = T_learn/dt_record+1; % 1 block simulation
record_hd_learn = zeros(n_hd,n_record_learn);
record_hr_learn = zeros(n_hr,n_record_learn);
record_r_learn = zeros(n_r,n_record_learn);
record_heading_learn = zeros(1,n_record_learn);
record_t_learn = zeros(1,n_record_learn);
record_i_learn = 1;

n_W_record_learn = T_learn/dt_W_record+1;
W_HR_HD_record_learn = zeros(n_hd,n_hr,n_W_record_learn);
W_R_HD_record_learn = zeros(n_hd,n_r,n_W_record_learn);
record_i_W_learn = 1;



%%% Run
for t = 0:dt:T_learn

    [block,t_rest,~] = F.block_calculate(t,dt,t_block,t_visual_cue);
    state = 'visual cue';

    if strcmpi(stimulate_type,'continued')
        input_ext = F.cal_stimulation(stimulation_position,n_hd,2*pi/n_hd,sti_neuron_num, I_sti);
    elseif strcmpi(stimulate_type,'shifted')
        % shifted stimulation, stimulation from 16 pairs
        if mod(t,dt_input)==0 % each pair continues dt_input = 2s 
            sti_idx = sti_idx + 1;
            if sti_idx > sti_num
                sti_idx = 1;
            end
        end

        mu = mu_stim(1,sti_idx);
        input_ext = stimulations(:,sti_idx);
    end


    s_r = F.ring_activity(n_r,kappa,mu,state);% Ring neurons

    %%% Input

    % velocity input to HR
    input_vel_HR = F.vel_input(input_vel_max,sat,v_0,v,n_hr);

    % R to HD
    input_R_HD = -W_R_HD*s_r; 

    % HR to HD
    input_HR_HD = W_HR_HD*s_hr;

    % HD to HD
    input_rec = W_rec*s_hd;


    % HD to HR
    input_HD_HR = W_HD_HR * s_hd;


    %%% update
    ds_hr = F.ds(s_hr,dt,t_hr,(input_HD_HR + input_vel_HR + I_Back_HR));
    ds_hd = F.ds(s_hd,dt,t_hd,(input_rec + input_HR_HD + input_R_HD + I_Back_HD + input_ext));

    % plastic rules from HRNs to HDNs
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        dW_HR_HD = F.nonlinear_pla_HR_HD(s_hr,s_hd,ita_vel,B_HR,B_HD,s_HR_0,s_HD_vel_0,W_HR_HD_max,dt,W_HR_HD);
    elseif strcmpi(pla_type_HR_HD, 'linear')
        dW_HR_HD = F.linear_pla_HR_HD(s_hr,s_hd,ita_vel,B_HR,s_HR_0,s_HD_vel_linear_0,W_HR_HD_max,dt,W_HR_HD);
    end
    
    % plastic rules from RNs to HDNs
    dW_R_HD = F.linear_pla_R_HD(s_r,s_hd,ita_vis,B_R,S_R_0,s_hd_vis_0,W_R_HD_max,dt,W_R_HD);


    %%% STEP 2
    s_hd_2 = s_hd + ds_hd;
    s_hr_2 = s_hr + ds_hr;
    W_HR_HD_2 = W_HR_HD + dW_HR_HD;
    W_R_HD_2 = W_R_HD + dW_R_HD;


    % R to HD
    input_R_HD = -W_R_HD_2*s_r; 

    % HR to HD
    input_HR_HD = W_HR_HD_2*s_hr_2;

    % HD to HD
    input_rec = W_rec*s_hd_2;


    % HD to HR
    input_HD_HR = W_HD_HR * s_hd_2;

    % STEP 2 update
    ds_hr_2 = F.ds(s_hr_2,dt,t_hr,(input_HD_HR + input_vel_HR + I_Back_HR));
    ds_hd_2 = F.ds(s_hd_2,dt,t_hd,(input_rec + input_HR_HD + input_R_HD + I_Back_HD + input_ext));

    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        dW_HR_HD_2 = F.nonlinear_pla_HR_HD(s_hr_2,s_hd_2,ita_vel,B_HR,B_HD,s_HR_0,s_HD_vel_0,W_HR_HD_max,dt,W_HR_HD_2);
    elseif strcmpi(pla_type_HR_HD, 'linear')
        dW_HR_HD_2 = F.linear_pla_HR_HD(s_hr_2,s_hd_2,ita_vel,B_HR,s_HR_0,s_HD_vel_linear_0,W_HR_HD_max,dt,W_HR_HD_2);
    end
    
    dW_R_HD_2 = F.linear_pla_R_HD(s_r,s_hd_2,ita_vis,B_R,S_R_0,s_hd_vis_0,W_R_HD_max,dt,W_R_HD_2);


    s_hd = s_hd + (ds_hd+ds_hd_2)/2;
    s_hr = s_hr + (ds_hr+ds_hr_2)/2;
    W_HR_HD = W_HR_HD + (dW_HR_HD+dW_HR_HD_2)/2;
    W_R_HD = W_R_HD + (dW_R_HD+dW_R_HD_2)/2;


    %%% Record
    if mod(t,dt_record)==0
        record_hd_learn(:,record_i_learn) = s_hd;
        record_hr_learn(:,record_i_learn) = s_hr;
        record_r_learn(:,record_i_learn) = s_r;
        record_t_learn(:,record_i_learn) = t;
        record_heading_learn(1,record_i_learn) = heading;
        record_i_learn = record_i_learn+1;    
    end

    if mod(t,dt_W_record)==0
       W_HR_HD_record_learn(:,:,record_i_W_learn) = W_HR_HD;
       W_R_HD_record_learn(:,:,record_i_W_learn) = W_R_HD;
       record_i_W_learn = record_i_W_learn + 1;
    end 


    %%% next step 

    if strcmpi(stimulate_type,'continued')
        % continued stimulation
        % v
        v_count = fix(t_rest/dt) + 1;
        v = v_record(v_count,block);
        v_rad = v/360*2*pi;
        mu = mu + v_rad*dt; 
        heading = heading + v*dt;
        heading = F.change_range(heading,0,360,360); % head direction [0,360)
        % stimulation position changes inverse
        stimulation_position  = stimulation_position-v*dt;
        stimulation_position = F.change_range(stimulation_position,0,360,360);
    elseif strcmpi(stimulate_type,'shifted')
        heading = mu/pi*180;
        heading = F.change_range(heading,0,360,360); % head direction [0,360)
    end



    if mod(t,50)==0
        fprintf('Learning phase\n');
        fprintf('time: %.1f\n', t);
    end


end

if strcmpi(stimulate_type,'continued')
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        save('record_learn.mat','record_hd_learn','record_hr_learn','record_t_learn','record_heading_learn','record_r_learn')
        save('W_HR_HD_record_learn.mat','W_HR_HD_record_learn')
        save('W_R_HD_record_learn.mat','W_R_HD_record_learn')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        save('record_learn_lin.mat','record_hd_learn','record_hr_learn','record_t_learn','record_heading_learn','record_v_probe')
        save('W_HR_HD_record_learn_lin.mat','W_HR_HD_record_learn')
        save('W_R_HD_record_learn_lin.mat','W_R_HD_record_learn')
    end

elseif strcmpi(stimulate_type,'shifted')
   if strcmpi(pla_type_HR_HD, 'Sigmoid')
        save('record_learn_shifted.mat','record_hd_learn','record_hr_learn','record_t_learn','record_heading_learn','record_r_learn')
        save('W_HR_HD_record_learn_shifted.mat','W_HR_HD_record_learn')
        save('W_R_HD_record_learn_shifted.mat','W_R_HD_record_learn')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        save('record_learn_lin_shifted.mat','record_hd_learn','record_hr_learn','record_t_learn','record_heading_learn','record_v_probe')
        save('W_HR_HD_record_learn_lin_shifted.mat','W_HR_HD_record_learn')
        save('W_R_HD_record_learn_lin_shifted.mat','W_R_HD_record_learn')
    end
end



%% 

%%% Probe


heading = mu/pi*180;
heading = F.change_range(heading,0,360,360);% initial head direction 

v = v_record(1,1); %initial v

%%% Record

n_record_probe = T_probe/dt_record+1; % 1 block simulation
record_hd_probe = zeros(n_hd,n_record_probe);
record_hr_probe = zeros(n_hr,n_record_probe);
record_heading_probe = zeros(1,n_record_probe);
record_t_probe = zeros(1,n_record_probe);
record_v_probe = zeros(1,n_record_probe);
record_i_probe = 1;

n_W_record_probe = T_probe/dt_W_record+1;
W_HR_HD_record_probe = zeros(n_hd,n_hr,n_W_record_probe);
W_R_HD_record_probe = zeros(n_hd,n_r,n_W_record_probe);
record_i_W_probe = 1;



%%% Run
for t = 0:dt:T_probe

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

    dW_R_HD = F.linear_pla_R_HD(s_r,s_hd,ita_vis,B_R,S_R_0,s_hd_vis_0,W_R_HD_max,dt,W_R_HD);


    %%% STEP 2
    s_hd_2 = s_hd + ds_hd;
    s_hr_2 = s_hr + ds_hr;
    W_HR_HD_2 = W_HR_HD + dW_HR_HD;
    W_R_HD_2 = W_R_HD + dW_R_HD;

    % R to HD
    input_R_HD = -W_R_HD_2*s_r; 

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

    dW_R_HD_2 = F.linear_pla_R_HD(s_r,s_hd_2,ita_vis,B_R,S_R_0,s_hd_vis_0,W_R_HD_max,dt,W_R_HD_2);


    s_hd = s_hd + (ds_hd+ds_hd_2)/2;
    s_hr = s_hr + (ds_hr+ds_hr_2)/2;
    W_HR_HD = W_HR_HD + (dW_HR_HD+dW_HR_HD_2)/2;
    W_R_HD = W_R_HD + (dW_R_HD+dW_R_HD_2)/2;


    %%% Record
    if mod(t,dt_record)==0
        record_hd_probe(:,record_i_probe) = s_hd;
        record_hr_probe(:,record_i_probe) = s_hr;
        record_t_probe(:,record_i_probe) = t;
        record_heading_probe(1,record_i_probe) = heading;
        record_v_probe(1,record_i_probe) = v;
        record_i_probe = record_i_probe+1;    
    end

    if mod(t,dt_W_record)==0
       W_HR_HD_record_probe(:,:,record_i_W_probe) = W_HR_HD;
       W_R_HD_record_probe(:,:,record_i_W_probe) = W_R_HD;
       record_i_W_probe = record_i_W_probe + 1;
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
        fprintf('Probe block: %d\n', block);
        fprintf('time: %.1f\n', t_rest);
    end


end


if strcmpi(stimulate_type,'continued')
    if strcmpi(pla_type_HR_HD, 'Sigmoid')
        save('record_probe.mat','record_hd_probe','record_hr_probe','record_t_probe','record_heading_probe','record_v_probe')
        save('W_HR_HD_record_probe.mat','W_HR_HD_record_probe')
        save('W_R_HD_record_probe.mat','W_R_HD_record_probe')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        save('record_probe_lin.mat','record_hd_probe','record_hr_probe','record_t_probe','record_heading_probe','record_v_probe')
        save('W_HR_HD_record_probe_lin.mat','W_HR_HD_record_probe')
        save('W_R_HD_record_probe_lin.mat','W_R_HD_record_probe')
    end

elseif strcmpi(stimulate_type,'shifted')
   if strcmpi(pla_type_HR_HD, 'Sigmoid')
        save('record_probe_shifted.mat','record_hd_probe','record_hr_probe','record_t_probe','record_heading_probe','record_v_probe')
        save('W_HR_HD_record_probe_shifted.mat','W_HR_HD_record_probe')
        save('W_R_HD_record_probe_shifted.mat','W_R_HD_record_probe')
    elseif strcmpi(pla_type_HR_HD, 'linear')
        save('record_learn_lin_shifted.mat','record_hd_learn','record_hr_learn','record_t_learn','record_heading_learn','record_v_probe')
        save('W_HR_HD_record_learn_lin_shifted.mat','W_HR_HD_record_learn')
        save('W_R_HD_record_learn_lin_shifted.mat','W_R_HD_record_learn')
    end
end

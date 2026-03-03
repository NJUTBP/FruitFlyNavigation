%%% Neuron Number
n_hd = 64;
n_hr = 64;
n_r = 64;



%%%Connection

% Visual Input W
a_vis = 0; % min inhibition
b_vis = 0.8; % max inhibition
sigma_vis = pi/4;

% Recurrent W
a_rec = 0.6; % max W
b_rec = -0.4; % min W
sigma_rec = pi/8;

% From HD to HR
W_HD_HR = 0.8;

% From HR to HD
f_rd = 0.05; % initial connection strengh of uniform connection




%%% Neuron activity
% Ring neurons
kappa = 15;

% Velocity Input
input_vel_max = 1.8; % max velocity input
sat = 0.1;
v_0 = 60; 

% Background input
I_Back_HD = 4; % HD input
I_Back_HR = -0.5; % HR input



%%%Simulation Parameter

%%% Delay time
t_hd = 0.02;%time constant of HDNs
t_hr = 0.7;%time constant of HRNs

%%% simulation time
t_block = 2500;  % time of each block
t_visual_cue = 2000;  % time of period with visual cue
dt = 0.0002;  % simulation time step
block_num = 8;
T = block_num*t_block;  % simulation time





%%% Record
dt_record = 0.01; % record time step

dt_W_record = 50; % record time step of connection



%%% Velocity plasticity

ita_vel = 0.2;
W_HR_HD_max =0.3;



B_HR =150;
s_HR_0 = 0.64;


B_HD = 100;
s_HD_vel_0 =0.82;

s_HD_vel_linear_0 = 0.85;

% pla_type_HR_HD = 'Sigmoid';
pla_type_HR_HD = 'linear';



%%% Visual plasticity

ita_vis = 0.03;
W_R_HD_max =0.8;

s_hd_vis_0 = 0.85;

S_R_0 = 0.78;
B_R = 60;






%%% Calculated
t_w = 1; % time window of error calculating

range_v_off = (-180:45:180);



%%% Environment setting



% environment selsct

% env = 'reversed visual cue';
% env = 'turning disable';
env = 'wind exposure';


%  environment parameters

g_re = -1;

g_dis_l = 0.2;
g_dis_r = 1;

v_wind = 35;
%cue expose in darkness
cue_position_num = 8;
cue_time = 1;
cue_interval = 10;

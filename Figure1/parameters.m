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
f_rd = 0.8;
rd_shift = 8;
connected_num = 2;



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
T = 2500;  % total simulation time
block_num = 1;

%%% Record
dt_record = 0.01; % record time step

%%% Calculated
t_w = 1; % time window of error calculating
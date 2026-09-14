clc;  
load('./Dataset/PS_ball_data.mat');
clear Gaussian_Noisy_RHSI_20; clear Gaussian_Noisy_RHSI_30; clear Gaussian_Noisy_RHSI_40;
clear Noisy_RHSI_20; clear Noisy_RHSI_30; clear Noisy_RHSI_40;

res_folder = './Results/PS_ball_data/Gaussian_Noisy_RHSI_20';
res_files = dir(fullfile(res_folder, 'K*.mat'));
assert(~isempty(res_files), 'Cannot fine K11* MAT file');
res_data = load(fullfile(res_folder, res_files.name));
R_hsi = res_data.x_rec;
clear res_folder; clear res_files; clear res_data;

img1 = double(HR_RHSI); img2 = double(R_hsi);
%% Using normalization
[H, W, band] = size(img1);
psnr_all = zeros(band, 1); ssim_all = zeros(band, 1);
img1 = reshape(img1, [H*W, band]);  img2 = reshape(img2, [H*W, band]);
for i = 1:H*W
    temp_spectral_1 = squeeze(img1(i, :)); 
    temp_spectral_2 = squeeze(img2(i, :));
    temp_spectral_1 = (temp_spectral_1 - min(temp_spectral_1(:))) ./ (max(temp_spectral_1(:)) - min(temp_spectral_1(:)));
    temp_spectral_2 = (temp_spectral_2 - min(temp_spectral_2(:))) ./ (max(temp_spectral_2(:)) - min(temp_spectral_2(:)));
    img1(i, :) = temp_spectral_1; 
    img2(i, :) = temp_spectral_2;
end
img1 = reshape(img1, [H, W, band]);  img2 = reshape(img2, [H, W, band]);

for i = 1:band
    temp_img1 = squeeze(img1(:, :, i)); temp_img2 = squeeze(img2(:, :, i));
    %temp_img1 = (temp_img1 - min(temp_img1(:))) ./ (max(temp_img1(:)) - min(temp_img1(:)));
    %temp_img2 = (temp_img2 - min(temp_img2(:))) ./ (max(temp_img2(:)) - min(temp_img2(:)));

    psnr_all(i, 1) = psnr(temp_img2, temp_img1);
    ssim_all(i, 1) = ssim(temp_img2, temp_img1);
end
mean(psnr_all)
mean(ssim_all)

%% Test all poit SAM
img1 = double(HR_RHSI); img2 = double(R_hsi);
[H, W, band] = size(img1);
img1 = reshape(img1, [H*W, band]);  img2 = reshape(img2, [H*W, band]);
SAM_all = zeros(H*W, 1);

for i = 1:H*W
    temp_spectral_1 = squeeze(img1(i, :)); 
    temp_spectral_2 = squeeze(img2(i, :));
    temp_spectral_1 = (temp_spectral_1 - min(temp_spectral_1(:))) ./ (max(temp_spectral_1(:)) - min(temp_spectral_1(:)));
    temp_spectral_2 = (temp_spectral_2 - min(temp_spectral_2(:))) ./ (max(temp_spectral_2(:)) - min(temp_spectral_2(:)));
    dot_product = dot(temp_spectral_1, temp_spectral_2);
    norm_x = norm(temp_spectral_1);
    norm_y = norm(temp_spectral_2);

    SAM_all(i, 1) = acos(dot_product / (norm_x * norm_y));
end
mean(SAM_all)

clear temp_spectral_1; clear temp_spectral_2; clear dot_product; clear norm_x;  clear norm_y;
clear img1; clear img2; clear temp_img1; clear temp_img2; 
clear H; clear  W; clear band; clear i; 
clc;  
a = 1;

if a == 1
    target_folder = 'A:\Working_Yurong\Working_RamanDenoise\All_results\CM_Layer10\Model_based_methods\N4_CM_layer10\';
    addpath target_folder;
    files = dir(fullfile(target_folder, '*.mat'));
    for k = 1:length(files)
        file = files(k).name
        full_path = fullfile(target_folder, file);

        if ~isempty(strfind(full_path, 'HR_RHSI'))
            continue;
        end

        data = load(full_path);
        if isfield(data, 'x_rec')
            R_hsi = data.x_rec;
        elseif isfield(data, 'R_hsi')
            R_hsi = data.R_hsi;
        elseif isfield(data, 'best_recon_avg')
            R_hsi = data.best_recon_avg;
        else
            warning('No R_hsi or x_rec found in %s. Skipping...', file);
            continue;
        end

        R_hsi = double(R_hsi);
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

        [~, name_no_ext, ~] = fileparts(file);
        method_name = strtok(name_no_ext, '_');  % 提取方法名
        new_name = sprintf('%s_PSNR_%.2f_SSIM_%.3f_SAM_%.3f_.mat', ...
            method_name, mean(psnr_all), mean(ssim_all), mean(SAM_all));

        if strcmp([name_no_ext, '.mat'], new_name)
            continue
        end
        movefile(full_path, fullfile(target_folder, new_name));
        fprintf('Renamed: %s -> %s\n', file, new_name)
    end
else        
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
end
function [mosaic, rmse_norm, rmse_raw] = main(file1,file2,method,varargin)
    rmse_norm = [];
    rmse_raw = [];
    show = true;
    pointsDir = '';
    outputDir = '';
    saveOutput = false;
    k = 0.2;
    if nargin == 0
        projectRoot = fileparts(mfilename('fullpath'));
        datasetRoot = fullfile(projectRoot, 'dataset');
        outputDir = fullfile(datasetRoot, 'results_sift');
        run_batch_sift(datasetRoot, 3, outputDir);
        mosaic = [];
        rmse_norm = [];
        rmse_raw = [];
        return
    end
    if nargin < 3
        method = 3;
    end
    if ~isempty(varargin)
        opts = varargin{1};
        if isstruct(opts)
            if isfield(opts,'show'); show = opts.show; end
            if isfield(opts,'pointsDir'); pointsDir = opts.pointsDir; end
            if isfield(opts,'outputDir'); outputDir = opts.outputDir; end
            if isfield(opts,'saveOutput'); saveOutput = opts.saveOutput; end
            if isfield(opts,'k'); k = opts.k; end
        end
    end
    image_1 = imread(file1);
    image_2 = imread(file2);
    I1 = single(rgb2gray(image_1));
    I2 = single(rgb2gray(image_2));
    [f1,d1] = vl_sift(I1);
    [f2,d2] = vl_sift(I2);
    [matches, scores] = vl_ubcmatch(d1, d2,1.5);
    Xp = f1(1:2,matches(1,:));
    X = [Xp;ones(1,size(Xp,2))];
    Yp = f2(1:2,matches(2,:));
    Y = [Yp;ones(1,size(Yp,2))];
    W = [X;Y];
    if method ==1
        H = Homo_prime(W);
    elseif method ==2
        H = Homo_norm(W);
    elseif method ==3
        H = Homo_ransac(W);
    end
    if isempty(H) || any(~isfinite(H(:)))
        return
    end
%     for x1 = 1:size(I1,2)
%         for y1 = 1:size(I1,1)
%             p1 = [x1;y1;1];
%             p2 = H*p1;
%             p2 = p2/p2(3);
%             x2 = round(p2(1));
%             y2 = round(p2(2));
%             if x2>0 && x2<=size(I1,2) && y2>0 && y2<=size(I1,1)
%                 I1new(y2,x2) = I1(y1,x1);
%             end
%         end
%     end
    TT = maketform('projective',H');
    [I1neww,xdata,ydata] = imtransform(I1,TT);
    xdataout=[min(1,xdata(1)) max(size(I2,2),xdata(2))];
    ydataout=[min(1,ydata(1)) max(size(I2,1),ydata(2))];
    I1new = imtransform(I1,TT,'Xdata',xdataout,'Ydata',ydataout,'XYScale',1);
    I2new = imtransform(I2,maketform('affine',eye(3)),'XData',xdataout,'YData',ydataout,'XYScale',1);
    mosaic = round(I1new/2+I2new/2);
    if ~isempty(pointsDir)
        [~, baseName, ~] = fileparts(file1);
        pointsFolder = fullfile(pointsDir, baseName);
        p1 = fullfile(pointsFolder, [baseName '_points.txt']);
        p2 = fullfile(pointsFolder, ['V' baseName(2:end) '_points.txt']);
        if exist(p1,'file') && exist(p2,'file')
            c1 = load(p1, '-ascii');
            c2 = load(p2, '-ascii');
            c1h = [c1 ones(size(c1,1),1)]';
            c2p = (H * c1h)';
            c2p = c2p(:,1:2) ./ c2p(:,3);
            diffs = c2 - c2p;
            rmse_raw = sqrt(mean(sum(diffs.^2, 2)));
            [h1, w1, ~] = size(image_1);
            [h2, w2, ~] = size(image_2);
            rmse_norm = RMSE_p(c2, c2p, w1, h1, w2, h2, k);
        end
    end
    
%     xdata
%     ydata
%     TT
%     I2 = imresize(I2,size(I
%     Inew = round((I1new+I2)/2);
    if show
        imshow(uint8(mosaic),'Xdata',xdata,'Ydata',ydata)
    end
    if saveOutput && ~isempty(outputDir) && ~isempty(rmse_norm)
        [~, baseName, ~] = fileparts(file1);
        outFolder = fullfile(outputDir, baseName);
        if ~exist(outFolder, 'dir')
            mkdir(outFolder);
        end
        outName = sprintf('RMSE=%.4f_SIFT.png', rmse_norm);
        imwrite(uint8(mosaic), fullfile(outFolder, outName));
    end
end

function run_batch_sift(datasetRoot, method, outputDir)
    if nargin < 2 || isempty(method)
        method = 3;
    end
    if nargin < 3 || isempty(outputDir)
        outputDir = fullfile(datasetRoot, 'results_sift');
    end
    infraDir = fullfile(datasetRoot, 'infrared', 'origin');
    visDir = fullfile(datasetRoot, 'visible', 'origin');
    pointsDir = fullfile(datasetRoot, 'points');
    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end
    files = dir(fullfile(infraDir, '*.png'));
    for i = 1:numel(files)
        file1 = fullfile(infraDir, files(i).name);
        visName = ['V' files(i).name(2:end)];
        file2 = fullfile(visDir, visName);
        if ~exist(file2, 'file')
            continue;
        end
        opts.show = false;
        opts.pointsDir = pointsDir;
        opts.outputDir = outputDir;
        opts.saveOutput = true;
        opts.k = 0.2;
        main(file1, file2, method, opts);
    end
end

function PMS_norm = RMSE_p(c1, c2, w1, h1, w2, h2, k)
    if nargin < 7
        k = 0.2;
    end
    differences = c1 - c2;
    RMSE = sqrt(mean(sum(differences.^2, 2)));
    diag1 = sqrt(w1^2 + h1^2);
    diag2 = sqrt(w2^2 + h2^2);
    avgDiag = mean([diag1, diag2]);
    RMSE_baseline = k * avgDiag;
    PMS_norm = 1 - (RMSE / RMSE_baseline);
end

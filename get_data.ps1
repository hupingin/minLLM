<#
    get_data.ps1 —— 下载公开的著名训练数据集（纯脚本，不依赖 Python/浏览器）

    用法示例：
      .\get_data.ps1 -List                      # 只列出可用数据集（不下载）
      .\get_data.ps1 -Name shakespeare          # 下载指定的一个数据集
      .\get_data.ps1 -Name shakespeare,poetry   # 下载多个（逗号分隔）
      .\get_data.ps1 -All                       # 下载全部
      .\get_data.ps1 -All -MaxMB 2              # 每个文件只保留前 2 MB（默认 2）

    下载结果统一放在 example\datasets\ 目录（与默认演示语料 example\data\ 分开，互不污染）。
    注意：ai 的 --max-file 默认也是 2 MB，两者一致；若要训练更大的文件，
    请同时给出，例如：.\get_data.ps1 -Name tinystories -MaxMB 8  +  --max-file 8
    训练示例见 README 的"公开数据集"一节。
#>
param(
    [string[]]$Name = @(),      # 要下载的数据集名（可多个）
    [switch]$All,               # 下载全部
    [switch]$List,              # 只列清单
    [string]$Dir = 'example\datasets',  # 保存目录（相对项目根目录）
    [int]$MaxMB = 2             # 每个文件保留的最大 MB（超出只截取前缀）
)

$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# 一、数据集清单：名字、下载地址、保存文件名、说明
#    全部选"公开、可直连、有代表性"的语料，方便对照论文与教程里的结果。
# ---------------------------------------------------------------------------
$catalog = @(
    [pscustomobject]@{
        Name  = 'shakespeare'
        Sub   = 'en'
        Url   = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        File  = 'tinyshakespeare.txt'
        Note  = 'Tiny Shakespeare：莎士比亚全集约 40 个剧本，字符级语言模型的经典入门基准（约 1.1 MB）'
    },
    [pscustomobject]@{
        Name  = 'tinystories'
        Sub   = 'en'
        Url   = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt'
        File  = 'tinystories.txt'
        Note  = 'TinyStories（验证集，GPT-4 生成）：用简单词汇写成的小故事，专门给小模型练手（约 22 MB，默认只取前 2 MB）'
    },
    [pscustomobject]@{
        Name  = 'poetry'
        Sub   = 'cn'
        Url   = 'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.0.json'
        File  = 'quan_tang_shi.json'
        Note  = 'chinese-poetry 全唐诗（第 0 卷）：中文古典诗歌，用来演示中文语料与跨语言微调（约 0.4 MB）'
    },
    [pscustomobject]@{
        Name  = 'songci'
        Sub   = 'cn'
        Url   = 'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%AE%8B%E8%AF%8D/ci.song.0.json'
        File  = 'song_ci.json'
        Note  = 'chinese-poetry 宋词（第 0 卷）：另一种中文文体，可与唐诗对比（约 0.4 MB）'
    }
)

# ---------------------------------------------------------------------------
# 二、-List：只打印清单
# ---------------------------------------------------------------------------
function Show-Catalog {
    Write-Host ''
    Write-Host '可下载的数据集：' -ForegroundColor Cyan
    foreach ($d in $catalog) {
        Write-Host ('  {0,-12} -> {1}' -f $d.Name, (Join-Path (Join-Path $Dir $d.Sub) $d.File)) -ForegroundColor Green
        Write-Host ('               {0}' -f $d.Note)
    }
    Write-Host ''
    Write-Host '用法：.\get_data.ps1 -Name shakespeare  或  .\get_data.ps1 -All' -ForegroundColor Yellow
    Write-Host ''
}

if ($List -or ($Name.Count -eq 0 -and -not $All)) {
    Show-Catalog      # 没给 -Name 也没给 -All 时，把清单当帮助信息
    if ($List) { exit 0 }
    $Name = @()       # 仅列清单，不下载
}

# ---------------------------------------------------------------------------
# 三、下载：curl.exe 支持断点跟随与重定向（-L），Windows 10 起自带
# ---------------------------------------------------------------------------
function Get-CurlPath {
    $cmd = Get-Command 'curl.exe' -ErrorAction SilentlyContinue   # 优先找独立可执行文件
    if ($cmd) { return $cmd.Source }
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'          # 再试系统目录
    if (Test-Path $curl) { return $curl }
    return $null
}

# 只保留文件前 $MaxBytes 字节：边读边写，不把整个大文件读进内存
function Keep-Prefix([string]$Path, [long]$MaxBytes) {
    $len = (Get-Item -LiteralPath $Path).Length
    if ($len -le $MaxBytes) { return $len }
    $tmp = "$Path.part"
    $in  = [System.IO.File]::OpenRead($Path)
    $out = [System.IO.File]::Create($tmp)
    try {
        $buf = New-Object byte[] (1MB)
        $left = $MaxBytes
        while ($left -gt 0) {
            $want = [Math]::Min([long]$buf.Length, $left)
            $n = $in.Read($buf, 0, [int]$want)
            if ($n -le 0) { break }
            $out.Write($buf, 0, $n)
            $left -= $n
        }
    } finally {
        $in.Close(); $out.Close()
    }
    Move-Item -LiteralPath $tmp -Destination $Path -Force
    return $MaxBytes
}

$curl = Get-CurlPath
if ($curl -eq $null) {
    Write-Host '[err] 找不到 curl.exe，请先安装 curl 或改用浏览器手动下载。' -ForegroundColor Red
    exit 1
}
if (-not (Test-Path -LiteralPath $Dir)) {
    New-Item -ItemType Directory -Path $Dir | Out-Null   # 首次运行自动创建目录
    Write-Host ('[dl ] 已创建目录 {0}' -f $Dir) -ForegroundColor DarkGray
}
$want = @($catalog)                               # 默认全部
if ($Name.Count -gt 0) {                          # 指定了 -Name 就只下载这些
    $want = @($catalog | Where-Object { $Name -contains $_.Name })
    $bad  = @($Name | Where-Object { ($catalog.Name) -notcontains $_ })   # 找出拼错的名字
    if ($bad.Count -gt 0) {
        Write-Host ('[err] 未知数据集：{0}' -f ($bad -join ', ')) -ForegroundColor Red
        Show-Catalog
        exit 1
    }
}

$totalBytes = 0L
foreach ($d in $want) {
    $outDir = Join-Path $Dir $d.Sub                      # 英文语料放 en\，中文语料放 cn\（目录可整体当语料喂给 --data）
    if (-not (Test-Path -LiteralPath $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null }
    $out = Join-Path $outDir $d.File
    $url = $d.Url
    Write-Host ('[dl ] 下载 {0}  <-  {1}' -f $out, $url) -ForegroundColor Cyan
    & $curl -sS -L --fail --retry 2 --connect-timeout 20 -o $out $url
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $out)) {
        Write-Host ('[err] 下载失败：{0}（网络不可达或地址变更）' -f $d.Name) -ForegroundColor Red
        continue
    }
    $raw = (Get-Item -LiteralPath $out).Length
    $kept = Keep-Prefix -Path $out -MaxBytes ([long]$MaxMB * 1MB)
    $cut = ''
    if ($kept -lt $raw) { $cut = ('（原 {0:N0} 字节，只保留前 {1} MB）' -f $raw, $MaxMB) }
    Write-Host ('[ok ] {0}：{1:N0} 字节{2}' -f $out, $kept, $cut) -ForegroundColor Green
    Write-Host ('      {0}' -f $d.Note) -ForegroundColor DarkGray
    $totalBytes += $kept
}

Write-Host ''
Write-Host ('[dl ] 完成：{0} 个文件，共 {1:N0} 字节' -f @($want).Count, $totalBytes) -ForegroundColor Cyan
Write-Host '下一步可以这样训练（详见 README）：' -ForegroundColor Yellow
Write-Host ('  .\build\bin\ai.exe train --data {0}\en\tinystories.txt --model example\models\base_stories.txt --steps 8000 --no-demo' -f $Dir)
Write-Host ('  .\build\bin\ai.exe train --data {0}\en\tinyshakespeare.txt --init example\models\base_stories.txt --model example\models\tuned_sonnet.txt --lr 0.002 --steps 2000 --no-demo' -f $Dir)
Write-Host ('  .\build\bin\ai.exe train --data {0}\cn --model example\models\tang_scratch.txt --steps 4000 --no-demo' -f $Dir)
Write-Host ('  .\build\bin\ai.exe gen --model example\models\tuned_sonnet.txt --prompt "Once upon a time" --len 300 --temp 0.7')
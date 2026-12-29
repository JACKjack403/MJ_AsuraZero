#define Title "AsuraZero · 修罗助手"

[Setup]
AppId=AsuraZero.MJ_AsuraZero
AppName={#Title}
AppVersion={#Version}
VersionInfoVersion={#Version}.0
AppPublisher=JACKjack403
AppPublisherURL=https://github.com/JACKjack403/MJ_AsuraZero
AppUpdatesURL=https://github.com/JACKjack403/MJ_AsuraZero/releases
DefaultDirName={localappdata}\Programs\AsuraZero
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableDirPage=no
DisableProgramGroupPage=yes
WizardStyle=modern
SetupIconFile=..\assets\asurazero.ico
UninstallDisplayIcon={app}\assets\asurazero.ico
OutputBaseFilename=AsuraZero-Setup-v{#Version}
Compression=lzma2/fast
SolidCompression=yes
RestartApplications=no
CloseApplicationsFilter=*.exe,*.dll,*.pyd

[Languages]
Name: "zh"; MessagesFile: "{#Deps}\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式"

[Files]
Source: "{#Deps}\vc_redist.x64.exe"; Flags: dontcopy nocompression
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\修罗助手"; Filename: "{app}\python\pythonw.exe"; Parameters: "-B -X utf8 ""{app}\launch.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\asurazero.ico"
Name: "{userdesktop}\修罗助手"; Filename: "{app}\python\pythonw.exe"; Parameters: "-B -X utf8 ""{app}\launch.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\asurazero.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-B -X utf8 ""{app}\launch.pyw"""; WorkingDir: "{app}"; Description: "启动修罗助手"; Flags: postinstall nowait skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
  Ver: Int64;
  OldDir: String;
begin
  Result := '';
  OldDir := '';
  RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\AsuraZero.MJ_AsuraZero_is1', 'InstallLocation', OldDir);
  if (OldDir <> '') and (CompareText(RemoveBackslashUnlessRoot(OldDir), ExpandConstant('{app}')) <> 0) then begin
    Result := '请使用原安装目录更新。若需更换目录，请先卸载旧版。';
    exit;
  end;
  if DirExists(ExpandConstant('{app}\.git')) or
     ((OldDir = '') and (FileExists(ExpandConstant('{app}\launch.pyw')) or
      FileExists(ExpandConstant('{app}\python\python.exe')))) then begin
    Result := '这个目录已有源码或其他程序，请选择独立的空目录。';
    exit;
  end;
  if GetPackedVersion(ExpandConstant('{sys}\msvcp140.dll'), Ver) and
     (ComparePackedVersion(Ver, PackVersionComponents(14, 44, 35211, 0)) >= 0) and
     FileExists(ExpandConstant('{sys}\msvcp140_1.dll')) then exit;
  ExtractTemporaryFile('vc_redist.x64.exe');
  if not Exec(ExpandConstant('{tmp}\vc_redist.x64.exe'), '/passive /norestart', '',
      SW_SHOW, ewWaitUntilTerminated, Code) then
    Result := '无法启动 Microsoft Visual C++ x64 运行库安装程序。'
  else if Code = 3010 then begin
    NeedsRestart := True;
    Result := '请重新启动 Windows 后再次运行安装程序。';
  end else if Code <> 0 then
    Result := 'Microsoft Visual C++ x64 运行库安装失败，错误码 ' + IntToStr(Code);
end;

; NSIS installer for the 64-bit Windows CLAP and VST3 builds of MostDynamicestEQ.
; Run from the repository root and pass the script by absolute path so the bundle
; and output paths resolve relative to the repository root:
;   makensis /DVERSION=<version> "<repo>\installer\windows.nsi"

Unicode True
ManifestDPIAware true

!include "MUI2.nsh"
!include "LogicLib.nsh"

!ifndef VERSION
  !define VERSION "0.0.0"
!endif

!define APP_NAME "MostDynamicestEQ"
!define ROOT "${__FILEDIR__}\.."
!define BUNDLE_DIR "${ROOT}\target\bundled"

Name "${APP_NAME} ${VERSION}"
OutFile "${ROOT}\dist\${APP_NAME}-${VERSION}-windows-x86_64-setup.exe"
InstallDir "$COMMONFILES64\${APP_NAME}"
RequestExecutionLevel admin
ShowInstDetails show
ShowUninstDetails show

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Function .onInit
  SetRegView 64
FunctionEnd

Section "VST3 plug-in (64-bit)" SecVST3
  SetRegView 64
  SetOutPath "$COMMONFILES64\VST3\${APP_NAME}.vst3"
  File /r "${BUNDLE_DIR}\${APP_NAME}.vst3\*.*"
SectionEnd

Section "CLAP plug-in (64-bit)" SecCLAP
  SetRegView 64
  SetOutPath "$COMMONFILES64\CLAP"
  File "${BUNDLE_DIR}\${APP_NAME}.clap"
SectionEnd

Section "-Install"
  SetRegView 64
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "NoModify" 1
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetRegView 64
  Delete "$COMMONFILES64\CLAP\${APP_NAME}.clap"
  RMDir /r "$COMMONFILES64\VST3\${APP_NAME}.vst3"
  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd

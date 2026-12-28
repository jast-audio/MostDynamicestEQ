//! Keyboard modifiers for the current frame.

#[derive(Clone, Copy, Default)]
pub(super) struct UiMods {
    modifiers: egui::Modifiers,
}

impl UiMods {
    pub(super) fn from_ui(ui: &egui::Ui) -> Self {
        Self::from_modifiers(ui.input(|i| i.modifiers))
    }

    pub(super) fn from_modifiers(modifiers: egui::Modifiers) -> Self {
        Self { modifiers }
    }

    pub(super) fn shift(self) -> bool {
        self.modifiers.shift
    }
}

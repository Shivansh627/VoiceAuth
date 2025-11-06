import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                           QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                           QProgressBar, QFrame, QMessageBox, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPalette, QColor, QFont

# Disable TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import classifier  # Import our new classifier module instead of the deep learning one

class ModernFrame(QFrame):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.StyledPanel)
        self.setStyleSheet("""
            ModernFrame {
                background-color: #ffffff;
                border-radius: 10px;
                border: 1px solid #e0e0e0;
            }
        """)
        self._layout = QVBoxLayout(self)
        if title:
            title_label = QLabel(title)
            title_label.setStyleSheet("""
                QLabel {
                    color: #2c3e50;
                    font-size: 16px;
                    font-weight: bold;
                    padding: 5px;
                }
            """)
            self._layout.addWidget(title_label)

    def layout(self):
        return self._layout

class ModernButton(QPushButton):
    def __init__(self, text, parent=None, primary=True):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        color = "#3498db" if primary else "#95a5a6"
        hover_color = "#2980b9" if primary else "#7f8c8d"
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {hover_color};
            }}
            QPushButton:disabled {{
                background-color: #bdc3c7;
            }}
        """)

class DeepVoiceGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Deep Voice Recognition")
        self.setMinimumSize(900, 600)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f6fa;
            }
        """)
        
        # Create main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # Title
        title_label = QLabel("Deep Voice Recognition")
        title_label.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                font-size: 32px;
                font-weight: bold;
                margin: 20px;
            }
        """)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        # Subtitle
        subtitle_label = QLabel("Analyze and detect real vs fake voice recordings")
        subtitle_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                font-size: 16px;
                margin-bottom: 20px;
            }
        """)
        subtitle_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle_label)

        # Create horizontal layout for two main sections
        horizontal_layout = QHBoxLayout()
        horizontal_layout.setSpacing(20)

        # Left Section - Model Training
        left_section = ModernFrame("Model Management")
        left_section.setMinimumWidth(400)
        left_layout = left_section.layout()
        left_layout.setSpacing(15)
        
        # Training description
        train_desc = QLabel("Train a new model using the dataset")
        train_desc.setWordWrap(True)
        train_desc.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                font-size: 14px;
                margin-bottom: 10px;
            }
        """)
        left_layout.addWidget(train_desc)
        
        # Train model button
        self.train_button = ModernButton("Train New Model", primary=False)
        self.train_button.clicked.connect(self.train_model)
        left_layout.addWidget(self.train_button)
        
        # Training status label
        self.train_status_label = QLabel("")
        self.train_status_label.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                font-size: 14px;
                padding: 10px;
                background-color: #f8f9fa;
                border-radius: 5px;
                margin-top: 10px;
            }
        """)
        self.train_status_label.setAlignment(Qt.AlignCenter)
        self.train_status_label.setWordWrap(True)
        left_layout.addWidget(self.train_status_label)
        
        # Add stretcher to push content to top
        left_layout.addStretch()
        
        # Right Section - Audio Analysis
        right_section = ModernFrame("Audio Analysis")
        right_section.setMinimumWidth(400)
        right_layout = right_section.layout()
        right_layout.setSpacing(15)

        # File selection
        file_button = ModernButton("Select Audio File")
        file_button.clicked.connect(self.select_audio_file)
        self.file_label = QLabel("No file selected")
        self.file_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                font-size: 14px;
                padding: 10px;
                background-color: #f8f9fa;
                border-radius: 5px;
            }
        """)
        right_layout.addWidget(file_button)
        right_layout.addWidget(self.file_label)
        
        # Analyze button
        self.analyze_button = ModernButton("Analyze Audio")
        self.analyze_button.clicked.connect(self.analyze_audio)
        self.analyze_button.setEnabled(False)
        right_layout.addWidget(self.analyze_button)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 5px;
                text-align: center;
                background-color: #f0f0f0;
                height: 12px;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 5px;
            }
        """)
        self.progress_bar.setVisible(False)
        right_layout.addWidget(self.progress_bar)
        
        # Results label
        self.result_label = QLabel("Results will appear here")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                font-size: 16px;
                padding: 20px;
                background-color: #f8f9fa;
                border-radius: 5px;
                min-height: 100px;
            }
        """)
        right_layout.addWidget(self.result_label)
        
        # Add stretcher to push content to top
        right_layout.addStretch()

        # Add both sections to horizontal layout
        horizontal_layout.addWidget(left_section)
        horizontal_layout.addWidget(right_section)
        
        # Add horizontal layout to main layout
        layout.addLayout(horizontal_layout)
        
        # Status bar
        self.statusBar().setStyleSheet("""
            QStatusBar {
                background-color: #ffffff;
                color: #7f8c8d;
            }
        """)
        self.statusBar().showMessage("Ready")
        
        self.selected_file = None
        
    def train_model(self):
        try:
            # Update UI to show training is starting
            self.train_button.setEnabled(False)
            self.train_button.setText("Training...")
            self.train_status_label.setStyleSheet("""
                QLabel {
                    color: #3498db;
                    font-size: 14px;
                    padding: 10px;
                    background-color: #f8f9fa;
                    border-radius: 5px;
                    margin-top: 10px;
                }
            """)
            self.train_status_label.setText("Training model... This may take several minutes.")
            self.statusBar().showMessage("Training model...")
            
            # Get paths
            data_dir = os.path.join(os.path.dirname(__file__), "kagglehub", "datasets", "birdy654", 
                                  "deep-voice-deepfake-voice-recognition", "versions", "2", "KAGGLE", "AUDIO")
            real_dir = os.path.join(data_dir, "REAL")
            fake_dir = os.path.join(data_dir, "FAKE")
            
            # Train the model
            classifier.train_model(real_dir, fake_dir)
            
            # Update UI to show success
            self.train_status_label.setStyleSheet("""
                QLabel {
                    color: #27ae60;
                    font-size: 14px;
                    padding: 10px;
                    background-color: #f8f9fa;
                    border-radius: 5px;
                    margin-top: 10px;
                }
            """)
            self.train_status_label.setText("✓ Model training completed successfully!")
            self.statusBar().showMessage("Model training completed")
        except Exception as e:
            # Update UI to show error
            self.train_status_label.setStyleSheet("""
                QLabel {
                    color: #e74c3c;
                    font-size: 14px;
                    padding: 10px;
                    background-color: #f8f9fa;
                    border-radius: 5px;
                    margin-top: 10px;
                }
            """)
            self.train_status_label.setText(f"❌ Error during training: {str(e)}")
            self.statusBar().showMessage("Model training failed")
        finally:
            self.train_button.setEnabled(True)
            self.train_button.setText("Train New Model")
    
    def select_audio_file(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            "",
            "Audio Files (*.wav *.mp3);;All Files (*)"
        )
        
        if file_name:
            self.selected_file = file_name
            self.file_label.setText(f"Selected: {os.path.basename(file_name)}")
            self.file_label.setStyleSheet("""
                QLabel {
                    color: #27ae60;
                    font-size: 14px;
                    padding: 10px;
                    background-color: #f8f9fa;
                    border-radius: 5px;
                }
            """)
            self.analyze_button.setEnabled(True)
            self.statusBar().showMessage(f"File selected: {os.path.basename(file_name)}")
    
    def analyze_audio(self):
        if not self.selected_file:
            return
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.analyze_button.setEnabled(False)
        self.statusBar().showMessage("Analyzing audio...")
        
        try:
            # Analyze the audio file using our classifier
            self.progress_bar.setValue(50)
            results = classifier.analyze_audio(self.selected_file)
            
            # Format the results
            prediction = "Fake" if results["is_fake"] else "Real"
            confidence = results["fake_probability"] if results["is_fake"] else results["real_probability"]
            
            result_text = f"Analysis complete!\n"
            result_text += f"Prediction: {prediction} Voice\n"
            result_text += f"Confidence: {confidence:.2%}"
            
            # Set result label color based on prediction
            color = "#e74c3c" if results["is_fake"] else "#27ae60"
            self.result_label.setStyleSheet(f"""
                QLabel {{
                    color: {color};
                    font-size: 16px;
                    padding: 20px;
                    background-color: #f8f9fa;
                    border-radius: 5px;
                    min-height: 100px;
                }}
            """)
            
            self.result_label.setText(result_text)
            self.progress_bar.setValue(100)
            self.statusBar().showMessage("Analysis completed")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error during analysis: {str(e)}")
            self.result_label.setText("Analysis failed. See error message.")
            self.statusBar().showMessage("Analysis failed")
        finally:
            self.progress_bar.setVisible(False)
            self.analyze_button.setEnabled(True)

def main():
    app = QApplication(sys.argv)
    
    # Set application-wide style
    app.setStyle("Fusion")
    
    window = DeepVoiceGUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
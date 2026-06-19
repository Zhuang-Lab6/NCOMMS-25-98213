import cv2
import numpy as np
import sys

class StereoIntensityProcessor:
    """Class for processing stereo camera images to extract intensity differences."""
    
    def __init__(self, camera_index=0, output_filename='output_video.avi'):
        """Initialize the stereo intensity processor.
        
        Args:
            camera_index: Index of the camera to use (default: 0)
            output_filename: Name of the output video file
        """
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            print("Error: Cannot open camera")
            sys.exit(1)
            
        # Get camera frame dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 30  # Default FPS if camera doesn't provide it
            
        print(f"Camera resolution: {self.frame_width}x{self.frame_height}")
        print(f"Camera FPS: {self.fps}")
        
        # Calculate split position for left and right images
        # Assuming left and right images are side by side
        self.split_pos = self.frame_width // 2
        
        # Initialize pixel offset variables
        self.x_offset = 0  # Horizontal offset
        self.y_offset = 0  # Vertical offset
        
        # Color mapping parameters
        self.max_value = 2.0  # Maximum value for color mapping (red)
        self.min_value = -2.0  # Minimum value for color mapping (blue)
        
        # Setup video writer for output
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = cv2.VideoWriter(output_filename, fourcc, self.fps, 
                                  (self.frame_width * 2, self.frame_height))
        
        # Create window and trackbars
        cv2.namedWindow('Stereo Intensity Processing')
        cv2.createTrackbar('X Offset', 'Stereo Intensity Processing', 0, 50, self.update_x_offset)
        cv2.createTrackbar('Y Offset', 'Stereo Intensity Processing', 0, 50, self.update_y_offset)
        
        # Center the trackbars around zero
        cv2.setTrackbarPos('X Offset', 'Stereo Intensity Processing', 25)
        cv2.setTrackbarPos('Y Offset', 'Stereo Intensity Processing', 25)
        
    def update_x_offset(self, val):
        """Update X offset value from trackbar."""
        self.x_offset = val - 25  # Center around zero
        
    def update_y_offset(self, val):
        """Update Y offset value from trackbar."""
        self.y_offset = val - 25  # Center around zero
        
    def extract_intensity(self, frame):
        """Extract intensity (grayscale) from a color frame.
        
        Args:
            frame: Input color frame
            
        Returns:
            Grayscale intensity matrix
        """
        # Convert to grayscale for intensity extraction
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray
        
    def apply_offset(self, image, x_offset, y_offset):
        """Apply pixel offset to an image.
        
        Args:
            image: Input image
            x_offset: Horizontal pixel offset
            y_offset: Vertical pixel offset
            
        Returns:
            Offset-adjusted image
        """
        if x_offset == 0 and y_offset == 0:
            return image
            
        # Create translation matrix
        M = np.float32([[1, 0, x_offset], [0, 1, y_offset]])
        
        # Apply translation
        rows, cols = image.shape
        shifted = cv2.warpAffine(image, M, (cols, rows))
        
        return shifted
        
    def compute_intensity_ratio(self, left_intensity, right_intensity):
        """Compute 2*(left-right)/(left+right) intensity ratio.
        
        Args:
            left_intensity: Left image intensity matrix
            right_intensity: Right image intensity matrix
            
        Returns:
            Computed ratio matrix
        """
        # Convert to float32 for accurate calculations
        left = left_intensity.astype(np.float32)
        right = right_intensity.astype(np.float32)
        
        # Avoid division by zero by adding small epsilon
        epsilon = 1e-10
        
        # Compute numerator and denominator
        numerator = 2.0 * (left - right)
        denominator = left + right + epsilon
        
        # Compute the ratio
        ratio = numerator / denominator
        
        # Clip values to range [-2, 2]
        ratio = np.clip(ratio, self.min_value, self.max_value)
        
        return ratio
        
    def map_ratio_to_color(self, ratio_matrix):
        """Map ratio values to color representation.
        
        Color mapping:
        - Maximum value (2): Red
        - Minimum value (-2): Blue
        - Zero: White
        - Others: Gradient colors
        
        Args:
            ratio_matrix: Matrix of ratio values
            
        Returns:
            Color-mapped image
        """
        # Normalize ratio to [0, 1] for color mapping
        normalized = (ratio_matrix - self.min_value) / (self.max_value - self.min_value)
        normalized = np.clip(normalized, 0, 1)
        
        # Create empty color image
        color_image = np.zeros((ratio_matrix.shape[0], ratio_matrix.shape[1], 3), dtype=np.uint8)
        
        # Map normalized values to colors
        # Values close to 0 (white) -> normalized = 0.5
        # Values close to -2 (blue) -> normalized = 0
        # Values close to 2 (red) -> normalized = 1
        
        # Separate channels for custom color mapping
        # Blue channel: high for low normalized values
        color_image[:, :, 0] = np.uint8(255 * (1.0 - normalized))
        
        # Green channel: symmetric around normalized=0.5
        color_image[:, :, 1] = np.uint8(255 * (1.0 - 2.0 * np.abs(normalized - 0.5)))
        
        # Red channel: high for high normalized values
        color_image[:, :, 2] = np.uint8(255 * normalized)
        
        return color_image
        
    def process_frame(self, frame):
        """Process a single frame from the camera.
        
        Args:
            frame: Input frame from camera
            
        Returns:
            processed_frame: Frame with both original and processed views
        """
        # Split frame into left and right images
        left_frame = frame[:, :self.split_pos]
        right_frame = frame[:, self.split_pos:]
        
        # Extract intensity from both frames
        left_intensity = self.extract_intensity(left_frame)
        right_intensity = self.extract_intensity(right_frame)
        
        # Apply offset to right image
        right_intensity_adjusted = self.apply_offset(right_intensity, self.x_offset, self.y_offset)
        
        # Compute intensity ratio
        ratio = self.compute_intensity_ratio(left_intensity, right_intensity_adjusted)
        
        # Map ratio to color
        processed_view = self.map_ratio_to_color(ratio)
        
        # Resize processed view to match original split size
        processed_view_resized = cv2.resize(processed_view, (self.split_pos, self.frame_height))
        
        # Create side-by-side display
        side_by_side = np.hstack((frame, processed_view_resized))
        
        # Add text information
        cv2.putText(side_by_side, f'X Offset: {self.x_offset}, Y Offset: {self.y_offset}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(side_by_side, 'Original', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(side_by_side, 'Processed', (self.frame_width + 10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(side_by_side, 'Press Q to quit', (10, self.frame_height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return side_by_side
        
    def run(self):
        """Main processing loop."""
        print("Starting stereo intensity processing...")
        print("Instructions:")
        print("1. Adjust X and Y offsets using trackbars")
        print("2. Press 'Q' to quit")
        print("3. Video is being saved to output_video.avi")
        
        while True:
            # Read frame from camera
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Cannot read frame from camera")
                break
                
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Display the result
            cv2.imshow('Stereo Intensity Processing', processed_frame)
            
            # Write to output video
            self.out.write(processed_frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    def cleanup(self):
        """Clean up resources."""
        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()
        print("Processing completed. Video saved to output_video.avi")

def main():
    """Main function to run the stereo intensity processor."""
    # Create processor instance
    processor = StereoIntensityProcessor(camera_index=0, output_filename='output_video.avi')
    
    try:
        # Run the processor
        processor.run()
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    finally:
        # Clean up resources
        processor.cleanup()

if __name__ == "__main__":
    main()